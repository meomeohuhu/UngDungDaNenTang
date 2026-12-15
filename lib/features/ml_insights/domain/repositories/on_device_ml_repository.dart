import 'dart:typed_data';

import 'package:dartz/dartz.dart';
import 'package:vital_up/core/error/failures.dart';
import 'package:vital_up/features/ml_insights/domain/entities/ml_food_prediction.dart';
import 'package:vital_up/features/ml_insights/domain/entities/ml_health_prediction.dart';
import 'package:vital_up/features/vita/domain/entities/health_snapshot.dart';

/// Contract for 100% offline on-device Machine Learning inference.
abstract class OnDeviceMlRepository {
  /// Runs the trained Health Readiness & Stress MLP + 7-day Ridge forecaster.
  Future<Either<Failure, MlHealthPrediction>> predictHealthReadiness(
    HealthSnapshot snapshot,
  );

  /// Classifies a food photo on-device using 24D visual features + MLP Softmax.
  Future<Either<Failure, MlFoodClassificationResult>> classifyFoodBytes(
    Uint8List imageBytes, {
    int topK = 3,
  });

  /// Returns model architecture & hold-out validation metrics from the bundle.
  Future<Either<Failure, Map<String, dynamic>>> getModelMetadata();
}
