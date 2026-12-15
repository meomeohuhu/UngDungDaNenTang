import 'package:dartz/dartz.dart';
import 'package:vital_up/core/error/failures.dart';
import 'package:vital_up/features/ml_insights/domain/entities/ml_health_prediction.dart';
import 'package:vital_up/features/ml_insights/domain/repositories/on_device_ml_repository.dart';
import 'package:vital_up/features/vita/domain/entities/health_snapshot.dart';

class PredictHealthReadiness {
  final OnDeviceMlRepository repository;

  const PredictHealthReadiness(this.repository);

  Future<Either<Failure, MlHealthPrediction>> call(HealthSnapshot snapshot) =>
      repository.predictHealthReadiness(snapshot);
}
