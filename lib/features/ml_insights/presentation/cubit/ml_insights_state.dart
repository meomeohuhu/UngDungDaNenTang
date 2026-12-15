import 'dart:typed_data';

import 'package:equatable/equatable.dart';
import 'package:vital_up/features/ml_insights/domain/entities/ml_food_prediction.dart';
import 'package:vital_up/features/ml_insights/domain/entities/ml_health_prediction.dart';

/// Preset biometric scenarios for real-time on-device neural inference demos.
enum MlHealthScenario {
  liveLogs,
  peakRecovery,
  examFatigue;

  String get label => switch (this) {
    MlHealthScenario.liveLogs => 'My logs',
    MlHealthScenario.peakRecovery => 'Peak rest',
    MlHealthScenario.examFatigue => 'High strain',
  };
}

/// Sample food presets for one-tap on-device visual classifier verification.
enum MlFoodSamplePreset {
  phoBo,
  comTam,
  saladUcGa,
  caHoi;

  String get label => switch (this) {
    MlFoodSamplePreset.phoBo => 'Pho Bo',
    MlFoodSamplePreset.comTam => 'Com Tam',
    MlFoodSamplePreset.saladUcGa => 'Chicken Salad',
    MlFoodSamplePreset.caHoi => 'Salmon',
  };
}

class MlInsightsState extends Equatable {
  final bool loading;
  final bool classifyingFood;
  final String? error;
  final MlHealthScenario scenario;
  final MlHealthPrediction? healthPrediction;
  final MlFoodClassificationResult? foodResult;
  final Uint8List? previewImageBytes;
  final String? selectedFoodSourceLabel;
  final Map<String, dynamic> modelMetadata;

  const MlInsightsState({
    this.loading = false,
    this.classifyingFood = false,
    this.error,
    this.scenario = MlHealthScenario.liveLogs,
    this.healthPrediction,
    this.foodResult,
    this.previewImageBytes,
    this.selectedFoodSourceLabel,
    this.modelMetadata = const {},
  });

  MlInsightsState copyWith({
    bool? loading,
    bool? classifyingFood,
    String? error,
    bool clearError = false,
    MlHealthScenario? scenario,
    MlHealthPrediction? healthPrediction,
    MlFoodClassificationResult? foodResult,
    Uint8List? previewImageBytes,
    String? selectedFoodSourceLabel,
    Map<String, dynamic>? modelMetadata,
  }) {
    return MlInsightsState(
      loading: loading ?? this.loading,
      classifyingFood: classifyingFood ?? this.classifyingFood,
      error: clearError ? null : (error ?? this.error),
      scenario: scenario ?? this.scenario,
      healthPrediction: healthPrediction ?? this.healthPrediction,
      foodResult: foodResult ?? this.foodResult,
      previewImageBytes: previewImageBytes ?? this.previewImageBytes,
      selectedFoodSourceLabel:
          selectedFoodSourceLabel ?? this.selectedFoodSourceLabel,
      modelMetadata: modelMetadata ?? this.modelMetadata,
    );
  }

  @override
  List<Object?> get props => [
    loading,
    classifyingFood,
    error,
    scenario,
    healthPrediction,
    foodResult,
    previewImageBytes,
    selectedFoodSourceLabel,
    modelMetadata,
  ];
}
