import 'dart:math' as math;
import 'dart:typed_data';

import 'package:dartz/dartz.dart';
import 'package:vital_up/core/error/failures.dart';
import 'package:vital_up/features/ml_insights/data/datasources/ml_model_asset_loader.dart';
import 'package:vital_up/features/ml_insights/data/engine/neural_tensor_math.dart';
import 'package:vital_up/features/ml_insights/data/engine/visual_food_feature_extractor.dart';
import 'package:vital_up/features/ml_insights/domain/entities/ml_food_prediction.dart';
import 'package:vital_up/features/ml_insights/domain/entities/ml_health_prediction.dart';
import 'package:vital_up/features/ml_insights/domain/repositories/on_device_ml_repository.dart';
import 'package:vital_up/features/vita/domain/entities/health_snapshot.dart';

class OnDeviceMlRepositoryImpl implements OnDeviceMlRepository {
  final MlModelAssetLoader loader;

  OnDeviceMlRepositoryImpl({required this.loader});

  /// Reference healthy baseline vector used for counterfactual feature attribution.
  static const List<double> _referenceBaseline = <double>[
    7.6, // sleep_hours
    7.5, // sleep_avg_7d
    0.9, // sleep_consistency
    0.9, // hydration_ratio
    0.85, // calorie_adherence
    0.85, // steps_ratio
    0.8, // active_minutes_ratio
    3.5, // screen_time_hours
    0.85, // meal_regularity
    0.0, // bmi_offset
  ];

  @override
  Future<Either<Failure, MlHealthPrediction>> predictHealthReadiness(
    HealthSnapshot snapshot,
  ) async {
    try {
      final bundle = await loader.load();
      final sw = Stopwatch()..start();

      final extracted = _extractHealthFeatures(snapshot);
      final z = NeuralTensorMath.standardize(
        extracted.values,
        bundle.healthMean,
        bundle.healthScale,
      );

      final probs = NeuralTensorMath.forwardMlp(
        z,
        bundle.healthClassifierLayers,
      );
      final rawRegScore = NeuralTensorMath.forwardMlp(
        z,
        bundle.healthRegressorLayers,
      ).first;
      final score = rawRegScore.round().clamp(5, 99);

      var bestIdx = 0;
      for (var i = 1; i < probs.length; i++) {
        if (probs[i] > probs[bestIdx]) bestIdx = i;
      }

      // Compute individual feature attributions via baseline replacement.
      final contributions = <FeatureContribution>[];
      for (var i = 0; i < extracted.values.length; i++) {
        final cf = List<double>.from(extracted.values);
        cf[i] = _referenceBaseline[i];
        final cfZ = NeuralTensorMath.standardize(
          cf,
          bundle.healthMean,
          bundle.healthScale,
        );
        final cfScore = NeuralTensorMath.forwardMlp(
          cfZ,
          bundle.healthRegressorLayers,
        ).first;
        final impact = rawRegScore - cfScore;
        contributions.add(
          FeatureContribution(
            featureKey: bundle.healthFeatureNames[i],
            label: extracted.labels[i],
            displayValue: extracted.displays[i],
            impact: double.parse(impact.toStringAsFixed(1)),
          ),
        );
      }
      contributions.sort(
        (a, b) => b.impact.abs().compareTo(a.impact.abs()),
      );

      final forecast = _predictWeight7d(snapshot, bundle);
      sw.stop();

      return Right(
        MlHealthPrediction(
          readinessScore: score,
          band: ReadinessBand.fromIndex(bestIdx),
          classProbabilities: probs,
          confidence: probs[bestIdx],
          contributions: contributions.take(5).toList(growable: false),
          weightForecast: forecast,
          inferenceMicros: math.max(1, sw.elapsedMicroseconds),
          modelVersion: bundle.version,
          tfliteVerified: bundle.tfliteVerified,
        ),
      );
    } catch (_) {
      return const Left(
        CacheFailure('Could not run on-device health prediction.'),
      );
    }
  }

  @override
  Future<Either<Failure, MlFoodClassificationResult>> classifyFoodBytes(
    Uint8List imageBytes, {
    int topK = 3,
  }) async {
    try {
      final bundle = await loader.load();
      final sw = Stopwatch()..start();

      final features = VisualFoodFeatureExtractor.extractFromBytes(imageBytes);
      if (features == null || features.length != 24) {
        return const Left(NoFoodDetectedFailure());
      }

      final z = NeuralTensorMath.standardize(
        features,
        bundle.foodMean,
        bundle.foodScale,
      );
      final probs = NeuralTensorMath.forwardMlp(z, bundle.foodClassifierLayers);
      sw.stop();

      final indexed = <({int index, double prob})>[
        for (var i = 0; i < probs.length; i++) (index: i, prob: probs[i]),
      ]..sort((a, b) => b.prob.compareTo(a.prob));

      final count = math.min(topK.clamp(1, 12), indexed.length);
      final candidates = <MlFoodCandidate>[
        for (var k = 0; k < count; k++)
          _buildCandidate(
            bundle.foodClasses[indexed[k].index],
            indexed[k].prob,
          ),
      ];

      return Right(
        MlFoodClassificationResult(
          candidates: candidates,
          inferenceMicros: math.max(1, sw.elapsedMicroseconds),
          tfliteVerified: bundle.tfliteVerified,
        ),
      );
    } catch (_) {
      return const Left(
        CacheFailure('Could not classify food image on device.'),
      );
    }
  }

  @override
  Future<Either<Failure, Map<String, dynamic>>> getModelMetadata() async {
    try {
      final bundle = await loader.load();
      return Right(bundle.metrics);
    } catch (_) {
      return const Left(CacheFailure('Could not read ML model metadata.'));
    }
  }

  MlFoodCandidate _buildCandidate(Map<String, dynamic> raw, double prob) {
    return MlFoodCandidate(
      id: raw['id'] as String,
      label: raw['label'] as String,
      displayName: raw['display_name'] as String,
      servingDescription: raw['serving'] as String,
      probability: prob,
      calories: (raw['calories'] as num).toDouble(),
      proteinG: (raw['protein_g'] as num).toDouble(),
      carbsG: (raw['carbs_g'] as num).toDouble(),
      fatG: (raw['fat_g'] as num).toDouble(),
      fiberG: (raw['fiber_g'] as num).toDouble(),
      sugarG: (raw['sugar_g'] as num).toDouble(),
      sodiumMg: (raw['sodium_mg'] as num).toDouble(),
    );
  }

  WeightForecast7d _predictWeight7d(
    HealthSnapshot s,
    LoadedMlBundle bundle,
  ) {
    final p = s.profile;
    final age = (p.age ?? 21).toDouble().clamp(13.0, 90.0);
    final isMale = (p.gender?.toLowerCase() == 'female') ? 0.0 : 1.0;
    final weightKg = (p.weightKg ?? 64.0).clamp(35.0, 180.0);
    final heightCm = (p.heightCm ?? (isMale > 0.5 ? 170.0 : 160.0)).clamp(
      130.0,
      215.0,
    );
    final dailyKcal = (s.avgCaloriesPerDay ??
            (s.caloriesToday > 0 ? s.caloriesToday : (s.calorieGoal ?? 2000)))
        .toDouble()
        .clamp(1000.0, 4200.0);
    final dailySteps = (s.stepsToday ?? 6500).toDouble().clamp(300.0, 25000.0);
    final activeMinWeek = s.activeMinutesThisWeek.toDouble().clamp(0.0, 600.0);

    final raw = <double>[
      age,
      isMale,
      weightKg,
      heightCm,
      dailyKcal,
      dailySteps,
      activeMinWeek,
    ];
    final z = NeuralTensorMath.standardize(
      raw,
      bundle.weightMean,
      bundle.weightScale,
    );
    final deltaKg = NeuralTensorMath.forwardLinear(
      z,
      bundle.weightCoef,
      bundle.weightIntercept,
    ).clamp(-2.5, 2.5);
    final dailyBalanceKcal = ((deltaKg * 7700.0) / 7.0).round();

    return WeightForecast7d(
      currentWeightKg: double.parse(weightKg.toStringAsFixed(1)),
      predictedDeltaKg: double.parse(deltaKg.toStringAsFixed(2)),
      estimatedDailyBalanceKcal: dailyBalanceKcal,
    );
  }

  ({List<double> values, List<String> labels, List<String> displays})
  _extractHealthFeatures(HealthSnapshot s) {
    final sleepH = (s.sleepLastNightHours ?? s.sleepAvgHours ?? 7.2).clamp(
      3.0,
      11.0,
    );
    final sleepAvg = (s.sleepAvgHours ?? sleepH).clamp(3.5, 10.5);
    final sleepCons = (1.0 - ((sleepH - sleepAvg).abs() / 4.0)).clamp(0.0, 1.0);

    final waterGoal = math.max(1000, s.waterGoalMl ?? 2200);
    final waterMl = s.waterTodayMl ?? (s.tracksWater ? 0 : 1800);
    final hydration = (waterMl / waterGoal).clamp(0.05, 1.5);

    final calGoal = math.max(1200, s.calorieGoal ?? 2000);
    final calActual = s.avgCaloriesPerDay ??
        (s.caloriesToday > 0 ? s.caloriesToday : calGoal);
    final calAdh = (1.0 - ((calActual - calGoal).abs() / calGoal)).clamp(
      0.1,
      1.0,
    );

    final steps = s.stepsToday ?? 6000;
    final stepsRatio = (steps / 8000.0).clamp(0.05, 1.5);

    final activeMin = s.activeMinutesThisWeek;
    final activeRatio = (activeMin / 150.0).clamp(0.0, 1.5);

    final screenH = ((s.screenTimeTodayMinutes ?? 240) / 60.0).clamp(
      0.2,
      14.0,
    );

    final mealReg = s.daysWithMealsThisWeek > 0
        ? (s.daysWithMealsThisWeek / 7.0).clamp(0.0, 1.0)
        : (s.mealsToday > 0 ? 0.7 : 0.65);

    final w = s.profile.weightKg;
    final hCm = s.profile.heightCm;
    double bmiOffset = 0.0;
    String bmiText = '22.0 BMI';
    if (w != null && hCm != null && hCm >= 120) {
      final hm = hCm / 100.0;
      final bmi = w / (hm * hm);
      bmiOffset = ((bmi - 22.0) / 10.0).clamp(-1.0, 1.8);
      bmiText = '${bmi.toStringAsFixed(1)} BMI';
    }

    return (
      values: <double>[
        sleepH,
        sleepAvg,
        sleepCons,
        hydration,
        calAdh,
        stepsRatio,
        activeRatio,
        screenH,
        mealReg,
        bmiOffset,
      ],
      labels: const <String>[
        'Last night sleep',
        '7-day sleep average',
        'Sleep consistency',
        'Hydration progress',
        'Calorie balance',
        'Daily steps',
        'Weekly active time',
        'Screen time load',
        'Meal regularity',
        'Body mass index',
      ],
      displays: <String>[
        '${sleepH.toStringAsFixed(1)} h',
        '${sleepAvg.toStringAsFixed(1)} h',
        '${(sleepCons * 100).round()}%',
        '${(hydration * 100).round()}%',
        '${(calAdh * 100).round()}%',
        '$steps steps',
        '$activeMin min / wk',
        '${screenH.toStringAsFixed(1)} h',
        '${(mealReg * 100).round()}%',
        bmiText,
      ],
    );
  }
}
