import 'dart:typed_data';

import 'package:dartz/dartz.dart';
import 'package:vital_up/core/error/failures.dart';
import 'package:vital_up/features/ml_insights/domain/entities/ml_food_prediction.dart';
import 'package:vital_up/features/ml_insights/domain/repositories/on_device_ml_repository.dart';

class ClassifyFoodOnDevice {
  final OnDeviceMlRepository repository;

  const ClassifyFoodOnDevice(this.repository);

  Future<Either<Failure, MlFoodClassificationResult>> call(
    Uint8List imageBytes, {
    int topK = 3,
  }) => repository.classifyFoodBytes(imageBytes, topK: topK);
}
