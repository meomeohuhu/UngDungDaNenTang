import 'dart:io';
import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:logger/logger.dart';
import 'package:supabase_flutter/supabase_flutter.dart';
import 'package:vital_up/core/cache/cache_store.dart';
import 'package:vital_up/core/error/failures.dart';
import 'package:vital_up/core/network/connectivity_service.dart';
import 'package:vital_up/features/food_scanner/data/repositories/food_recognition_repository_impl.dart';
import 'package:vital_up/features/ml_insights/data/datasources/ml_model_asset_loader.dart';
import 'package:vital_up/features/ml_insights/data/engine/neural_tensor_math.dart';
import 'package:vital_up/features/ml_insights/data/engine/visual_food_feature_extractor.dart';
import 'package:vital_up/features/ml_insights/data/repositories/on_device_ml_repository_impl.dart';
import 'package:vital_up/features/ml_insights/data/services/on_device_food_classifier_adapter.dart';
import 'package:vital_up/features/ml_insights/domain/entities/ml_health_prediction.dart';
import 'package:vital_up/features/vita/domain/entities/health_snapshot.dart';

class _OfflineConnectivity extends ConnectivityService {
  @override
  bool get hasNetwork => false;

  @override
  bool get isOnline => false;
}

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  late MlModelAssetLoader loader;
  late OnDeviceMlRepositoryImpl repository;

  setUp(() {
    loader = MlModelAssetLoader();
    repository = OnDeviceMlRepositoryImpl(loader: loader);
  });

  group('NeuralTensorMath', () {
    test('softmax is normalized and invariant to large logit shifts', () {
      final p1 = NeuralTensorMath.softmax(const [1.0, 2.0, 3.0]);
      final p2 = NeuralTensorMath.softmax(const [1001.0, 1002.0, 1003.0]);
      final sum = p1.reduce((a, b) => a + b);

      expect(sum, closeTo(1.0, 1e-6));
      for (var i = 0; i < 3; i++) {
        expect(p1[i], closeTo(p2[i], 1e-6));
      }
      expect(p1[2], greaterThan(p1[1]));
      expect(p1[1], greaterThan(p1[0]));
    });

    test('standardize applies Z-score normalization safely with zero scale', () {
      final z = NeuralTensorMath.standardize(
        const [10.0, 5.0],
        const [6.0, 5.0],
        const [2.0, 0.0],
      );
      expect(z[0], closeTo(2.0, 1e-9));
      expect(z[1], closeTo(0.0, 1e-9));
    });
  });

  group('Bundled TFLite & neural assets', () {
    test('loads trained weights and verifies TFL3 FlatBuffer magic bytes', () async {
      final bundle = await loader.load();
      expect(bundle.tfliteVerified, isTrue);
      expect(bundle.healthFeatureNames.length, 10);
      expect(bundle.healthClassLabels.length, 4);
      expect(bundle.foodClasses.length, 12);
      expect(bundle.healthClassifierLayers.length, 3);
      expect(bundle.foodClassifierLayers.length, 3);
    });
  });

  group('Health Readiness & Stress MLP inference', () {
    test('distinguishes optimal recovery from high burnout strain offline', () async {
      final now = DateTime(2026, 12, 15, 14);
      final optimalSnapshot = HealthSnapshot(
        takenAt: now,
        profile: const ProfileSnapshot(
          age: 21,
          gender: 'male',
          weightKg: 66,
          heightCm: 173,
        ),
        mealsToday: 3,
        caloriesToday: 2100,
        calorieGoal: 2100,
        mealsThisWeek: 21,
        daysWithMealsThisWeek: 7,
        avgCaloriesPerDay: 2080,
        sleepLastNightHours: 7.9,
        sleepAvgHours: 7.8,
        sleepNightsLogged: 7,
        waterTodayMl: 2500,
        waterGoalMl: 2500,
        tracksWater: true,
        screenTimeTodayMinutes: 120,
        stepsToday: 10500,
        workoutsThisWeek: 4,
        activeMinutesThisWeek: 190,
      );

      final strainedSnapshot = HealthSnapshot(
        takenAt: now,
        profile: const ProfileSnapshot(
          age: 21,
          gender: 'male',
          weightKg: 66,
          heightCm: 173,
        ),
        mealsToday: 1,
        caloriesToday: 1100,
        calorieGoal: 2100,
        mealsThisWeek: 8,
        daysWithMealsThisWeek: 3,
        avgCaloriesPerDay: 1300,
        sleepLastNightHours: 4.1,
        sleepAvgHours: 4.9,
        sleepNightsLogged: 6,
        waterTodayMl: 600,
        waterGoalMl: 2500,
        tracksWater: true,
        screenTimeTodayMinutes: 560,
        stepsToday: 1400,
        workoutsThisWeek: 0,
        activeMinutesThisWeek: 15,
      );

      final optRes = await repository.predictHealthReadiness(optimalSnapshot);
      final strRes = await repository.predictHealthReadiness(strainedSnapshot);

      final opt = optRes.getOrElse(() => throw StateError('Expected Right'));
      final str = strRes.getOrElse(() => throw StateError('Expected Right'));

      expect(opt.readinessScore, greaterThan(str.readinessScore + 25));
      expect(
        opt.band,
        anyOf(ReadinessBand.optimal, ReadinessBand.balanced),
      );
      expect(
        str.band,
        anyOf(ReadinessBand.highBurnoutRisk, ReadinessBand.mildFatigue),
      );
      expect(
        opt.classProbabilities.reduce((a, b) => a + b),
        closeTo(1.0, 1e-5),
      );
      expect(opt.contributions.length, 5);
      expect(opt.tfliteVerified, isTrue);
    });
  });

  group('Visual Food Classifier & offline FoodScanner integration', () {
    test('classifies synthesized Vietnamese & healthy dish images accurately', () async {
      final phoBytes = VisualFoodFeatureExtractor.synthesizePresetDishPng(
        centerRgb: const [0.72, 0.58, 0.42],
        outerRgb: const [0.82, 0.78, 0.72],
        accentRgb: const [0.22, 0.62, 0.24],
        edgeLevel: 0.42,
      );
      final saladBytes = VisualFoodFeatureExtractor.synthesizePresetDishPng(
        centerRgb: const [0.34, 0.68, 0.26],
        outerRgb: const [0.26, 0.58, 0.22],
        accentRgb: const [0.82, 0.72, 0.54],
        edgeLevel: 0.68,
      );

      final phoRes = await repository.classifyFoodBytes(phoBytes, topK: 3);
      final saladRes = await repository.classifyFoodBytes(saladBytes, topK: 3);

      final pho = phoRes.getOrElse(() => throw StateError('Expected Right'));
      final salad = saladRes.getOrElse(() => throw StateError('Expected Right'));

      expect(pho.topCandidate!.label, 'Pho Bo');
      expect(pho.topCandidate!.calories, 430);
      expect(salad.topCandidate!.label, 'Salad Uc Ga');
      expect(salad.topCandidate!.proteinG, 35.0);
    });

    test('returns NoFoodDetectedFailure for corrupt non-image bytes', () async {
      final bad = Uint8List.fromList(List<int>.generate(64, (i) => i));
      final res = await repository.classifyFoodBytes(bad);
      expect(
        res.swap().getOrElse(() => const ServerFailure()),
        isA<NoFoodDetectedFailure>(),
      );
    });

    test('FoodRecognitionRepositoryImpl serves offline scan via on-device ML', () async {
      final tempDir = Directory.systemTemp.createTempSync('vku_ml_scan_test');
      final offline = _OfflineConnectivity();
      final client = SupabaseClient('http://127.0.0.1:9', 'anon');
      addTearDown(() async {
        await client.dispose();
        if (tempDir.existsSync()) tempDir.deleteSync(recursive: true);
      });

      final pngBytes = VisualFoodFeatureExtractor.synthesizePresetDishPng(
        centerRgb: const [0.55, 0.30, 0.16],
        outerRgb: const [0.92, 0.91, 0.86],
        accentRgb: const [0.85, 0.35, 0.18],
        edgeLevel: 0.55,
      );
      final photoFile = File('${tempDir.path}/com_tam.png')
        ..writeAsBytesSync(pngBytes);

      final recognitionRepo = FoodRecognitionRepositoryImpl(
        logger: Logger(level: Level.off),
        supabaseClient: client,
        cacheStore: CacheStore(offline, directory: tempDir),
        connectivity: offline,
        onDeviceClassifier: OnDeviceFoodClassifierAdapter(repository),
      );

      final result = await recognitionRepo.recognizeFood(photoFile);
      final foods = result.getOrElse(
        () => throw StateError('Expected offline ML recognition, got $result'),
      );

      expect(foods, hasLength(1));
      expect(foods.single.item.name, contains('Com Tam'));
      expect(foods.single.nutrition, isNotNull);
      expect(foods.single.nutrition!.calories, 620);
    });
  });
}
