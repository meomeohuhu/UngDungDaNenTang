import 'package:equatable/equatable.dart';

/// Four clinical readiness & stress bands predicted by the on-device MLP.
enum ReadinessBand {
  optimal,
  balanced,
  mildFatigue,
  highBurnoutRisk;

  String get label => switch (this) {
    ReadinessBand.optimal => 'Optimal readiness',
    ReadinessBand.balanced => 'Balanced',
    ReadinessBand.mildFatigue => 'Mild fatigue',
    ReadinessBand.highBurnoutRisk => 'High burnout risk',
  };

  String get summary => switch (this) {
    ReadinessBand.optimal =>
      'Recovery, hydration and activity signals align well for training today.',
    ReadinessBand.balanced =>
      'Your daily habits are steady. Keep sleep and hydration consistent.',
    ReadinessBand.mildFatigue =>
      'Early fatigue signals detected. Prioritise rest and lighter sessions.',
    ReadinessBand.highBurnoutRisk =>
      'Elevated strain across sleep, screen load or recovery. Take an easy day.',
  };

  static ReadinessBand fromIndex(int index) => switch (index) {
    0 => ReadinessBand.optimal,
    1 => ReadinessBand.balanced,
    2 => ReadinessBand.mildFatigue,
    _ => ReadinessBand.highBurnoutRisk,
  };
}

/// How much one input feature shifted the neural readiness score.
class FeatureContribution extends Equatable {
  final String featureKey;
  final String label;
  final String displayValue;

  /// Signed score delta in readiness points.
  final double impact;

  const FeatureContribution({
    required this.featureKey,
    required this.label,
    required this.displayValue,
    required this.impact,
  });

  bool get isPositive => impact >= 0;

  @override
  List<Object?> get props => [featureKey, label, displayValue, impact];
}

/// Seven-day weight & metabolic energy balance projection from Ridge model.
class WeightForecast7d extends Equatable {
  final double currentWeightKg;
  final double predictedDeltaKg;
  final int estimatedDailyBalanceKcal;

  const WeightForecast7d({
    required this.currentWeightKg,
    required this.predictedDeltaKg,
    required this.estimatedDailyBalanceKcal,
  });

  double get projectedWeightKg => currentWeightKg + predictedDeltaKg;

  @override
  List<Object?> get props => [
    currentWeightKg,
    predictedDeltaKg,
    estimatedDailyBalanceKcal,
  ];
}

/// Full output of the on-device Health Readiness & Stress neural model.
class MlHealthPrediction extends Equatable {
  final int readinessScore;
  final ReadinessBand band;
  final List<double> classProbabilities;
  final double confidence;
  final List<FeatureContribution> contributions;
  final WeightForecast7d weightForecast;
  final int inferenceMicros;
  final String modelVersion;
  final bool tfliteVerified;

  const MlHealthPrediction({
    required this.readinessScore,
    required this.band,
    required this.classProbabilities,
    required this.confidence,
    required this.contributions,
    required this.weightForecast,
    required this.inferenceMicros,
    required this.modelVersion,
    required this.tfliteVerified,
  });

  /// Derived stress index (0 calm - 100 strained) inverse to readiness.
  int get stressIndex => (100 - readinessScore).clamp(0, 100);

  @override
  List<Object?> get props => [
    readinessScore,
    band,
    classProbabilities,
    confidence,
    contributions,
    weightForecast,
    inferenceMicros,
    modelVersion,
    tfliteVerified,
  ];
}
