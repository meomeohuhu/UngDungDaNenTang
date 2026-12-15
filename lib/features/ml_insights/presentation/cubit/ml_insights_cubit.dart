import 'dart:typed_data';

import 'package:flutter_bloc/flutter_bloc.dart';
import 'package:vital_up/features/ml_insights/data/engine/visual_food_feature_extractor.dart';
import 'package:vital_up/features/ml_insights/domain/repositories/on_device_ml_repository.dart';
import 'package:vital_up/features/ml_insights/domain/usecases/classify_food_on_device.dart';
import 'package:vital_up/features/ml_insights/domain/usecases/predict_health_readiness.dart';
import 'package:vital_up/features/ml_insights/presentation/cubit/ml_insights_state.dart';
import 'package:vital_up/features/vita/domain/entities/health_snapshot.dart';

typedef HealthSnapshotLoader = Future<HealthSnapshot> Function();

class MlInsightsCubit extends Cubit<MlInsightsState> {
  final PredictHealthReadiness predictHealthReadiness;
  final ClassifyFoodOnDevice classifyFoodOnDevice;
  final OnDeviceMlRepository repository;
  final HealthSnapshotLoader snapshotLoader;

  MlInsightsCubit({
    required this.predictHealthReadiness,
    required this.classifyFoodOnDevice,
    required this.repository,
    required this.snapshotLoader,
  }) : super(const MlInsightsState());

  @override
  void emit(MlInsightsState state) {
    if (!isClosed) super.emit(state);
  }

  Future<void> load() async {
    final hasData = state.healthPrediction != null;
    if (!hasData) {
      emit(state.copyWith(loading: true, clearError: true));
    }
    try {
      final metaEither = await repository.getModelMetadata();
      final meta = metaEither.getOrElse(() => const {});
      final snapshot = await _snapshotFor(state.scenario);
      final predEither = await predictHealthReadiness(snapshot);

      predEither.fold(
        (failure) => emit(
          state.copyWith(
            loading: false,
            error: failure.message,
            modelMetadata: meta,
          ),
        ),
        (prediction) => emit(
          state.copyWith(
            loading: false,
            clearError: true,
            healthPrediction: prediction,
            modelMetadata: meta,
          ),
        ),
      );

      if (state.foodResult == null) {
        await runSampleFoodPreset(MlFoodSamplePreset.phoBo);
      }
    } catch (_) {
      emit(
        state.copyWith(
          loading: false,
          error: "Couldn't load on-device ML insights. Try again.",
        ),
      );
    }
  }

  Future<void> selectScenario(MlHealthScenario scenario) async {
    emit(state.copyWith(scenario: scenario, clearError: true));
    try {
      final snapshot = await _snapshotFor(scenario);
      final predEither = await predictHealthReadiness(snapshot);
      predEither.fold(
        (failure) => emit(state.copyWith(error: failure.message)),
        (prediction) => emit(
          state.copyWith(healthPrediction: prediction, clearError: true),
        ),
      );
    } catch (_) {
      emit(
        state.copyWith(
          error: "Couldn't update the prediction. Try again.",
        ),
      );
    }
  }

  Future<void> classifyPhotoBytes(
    Uint8List bytes, {
    String sourceLabel = 'Selected photo',
  }) async {
    emit(state.copyWith(classifyingFood: true, clearError: true));
    final result = await classifyFoodOnDevice(bytes, topK: 3);
    result.fold(
      (failure) => emit(
        state.copyWith(
          classifyingFood: false,
          error: failure.message,
        ),
      ),
      (classification) => emit(
        state.copyWith(
          classifyingFood: false,
          clearError: true,
          foodResult: classification,
          previewImageBytes: bytes,
          selectedFoodSourceLabel: sourceLabel,
        ),
      ),
    );
  }

  Future<void> runSampleFoodPreset(MlFoodSamplePreset preset) async {
    final bytes = switch (preset) {
      MlFoodSamplePreset.phoBo =>
        VisualFoodFeatureExtractor.synthesizePresetDishPng(
          centerRgb: const [0.72, 0.58, 0.42],
          outerRgb: const [0.82, 0.78, 0.72],
          accentRgb: const [0.22, 0.62, 0.24],
          edgeLevel: 0.42,
        ),
      MlFoodSamplePreset.comTam =>
        VisualFoodFeatureExtractor.synthesizePresetDishPng(
          centerRgb: const [0.55, 0.30, 0.16],
          outerRgb: const [0.92, 0.91, 0.86],
          accentRgb: const [0.85, 0.35, 0.18],
          edgeLevel: 0.55,
        ),
      MlFoodSamplePreset.saladUcGa =>
        VisualFoodFeatureExtractor.synthesizePresetDishPng(
          centerRgb: const [0.34, 0.68, 0.26],
          outerRgb: const [0.26, 0.58, 0.22],
          accentRgb: const [0.82, 0.72, 0.54],
          edgeLevel: 0.68,
        ),
      MlFoodSamplePreset.caHoi =>
        VisualFoodFeatureExtractor.synthesizePresetDishPng(
          centerRgb: const [0.90, 0.45, 0.34],
          outerRgb: const [0.32, 0.52, 0.30],
          accentRgb: const [0.92, 0.84, 0.38],
          edgeLevel: 0.50,
        ),
    };
    await classifyPhotoBytes(bytes, sourceLabel: 'Sample: ${preset.label}');
  }

  Future<HealthSnapshot> _snapshotFor(MlHealthScenario scenario) async {
    final now = DateTime.now();
    return switch (scenario) {
      MlHealthScenario.liveLogs => await snapshotLoader(),
      MlHealthScenario.peakRecovery => HealthSnapshot(
        takenAt: now,
        profile: const ProfileSnapshot(
          age: 21,
          gender: 'male',
          weightKg: 65.0,
          heightCm: 172.0,
        ),
        mealsToday: 3,
        caloriesToday: 2050,
        calorieGoal: 2100,
        mealsThisWeek: 21,
        daysWithMealsThisWeek: 7,
        avgCaloriesPerDay: 2060,
        sleepLastNightHours: 7.9,
        sleepAvgHours: 7.8,
        sleepNightsLogged: 7,
        waterTodayMl: 2450,
        waterGoalMl: 2500,
        tracksWater: true,
        screenTimeTodayMinutes: 135,
        stepsToday: 9600,
        workoutsThisWeek: 4,
        distanceThisWeekKm: 18.5,
        activeMinutesThisWeek: 185,
      ),
      MlHealthScenario.examFatigue => HealthSnapshot(
        takenAt: now,
        profile: const ProfileSnapshot(
          age: 21,
          gender: 'male',
          weightKg: 65.0,
          heightCm: 172.0,
        ),
        mealsToday: 1,
        caloriesToday: 1250,
        calorieGoal: 2100,
        mealsThisWeek: 9,
        daysWithMealsThisWeek: 4,
        avgCaloriesPerDay: 1450,
        sleepLastNightHours: 4.6,
        sleepAvgHours: 5.4,
        sleepNightsLogged: 6,
        waterTodayMl: 850,
        waterGoalMl: 2500,
        tracksWater: true,
        screenTimeTodayMinutes: 510,
        stepsToday: 2100,
        workoutsThisWeek: 0,
        distanceThisWeekKm: 1.2,
        activeMinutesThisWeek: 25,
      ),
    };
  }
}
