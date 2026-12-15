import 'package:equatable/equatable.dart';

/// One dish candidate scored by the on-device Visual Food MLP classifier.
class MlFoodCandidate extends Equatable {
  final String id;
  final String label;
  final String displayName;
  final String servingDescription;
  final double probability;
  final double calories;
  final double proteinG;
  final double carbsG;
  final double fatG;
  final double fiberG;
  final double sugarG;
  final double sodiumMg;

  const MlFoodCandidate({
    required this.id,
    required this.label,
    required this.displayName,
    required this.servingDescription,
    required this.probability,
    required this.calories,
    required this.proteinG,
    required this.carbsG,
    required this.fatG,
    required this.fiberG,
    required this.sugarG,
    required this.sodiumMg,
  });

  @override
  List<Object?> get props => [
    id,
    label,
    displayName,
    servingDescription,
    probability,
    calories,
    proteinG,
    carbsG,
    fatG,
    fiberG,
    sugarG,
    sodiumMg,
  ];
}

/// Top-K predictions from on-device visual food classification.
class MlFoodClassificationResult extends Equatable {
  final List<MlFoodCandidate> candidates;
  final int inferenceMicros;
  final bool tfliteVerified;

  const MlFoodClassificationResult({
    required this.candidates,
    required this.inferenceMicros,
    required this.tfliteVerified,
  });

  MlFoodCandidate? get topCandidate =>
      candidates.isEmpty ? null : candidates.first;

  bool get isConfident =>
      topCandidate != null && topCandidate!.probability >= 0.45;

  @override
  List<Object?> get props => [candidates, inferenceMicros, tfliteVerified];
}
