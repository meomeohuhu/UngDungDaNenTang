import 'dart:typed_data';

import 'package:vital_up/features/food_scanner/domain/entities/food_item.dart';
import 'package:vital_up/features/food_scanner/domain/entities/nutrition_info.dart';
import 'package:vital_up/features/food_scanner/domain/entities/recognized_food.dart';
import 'package:vital_up/features/ml_insights/domain/repositories/on_device_ml_repository.dart';

/// Adapts the on-device Visual Food MLP classifier to `FoodRecognitionRepository`
/// so meal photo scans continue working 100% offline when there is no network.
class OnDeviceFoodClassifierAdapter {
  final OnDeviceMlRepository mlRepository;

  const OnDeviceFoodClassifierAdapter(this.mlRepository);

  /// Returns recognized foods with full macro breakdown, or null if the bytes
  /// do not decode into a valid food image.
  Future<List<RecognizedFood>?> recognizeOffline(Uint8List imageBytes) async {
    final res = await mlRepository.classifyFoodBytes(imageBytes, topK: 1);
    return res.fold((_) => null, (classification) {
      final top = classification.topCandidate;
      if (top == null) return null;

      final item = FoodItem(
        id: top.id,
        name: top.displayName,
        confidenceScore: top.probability.clamp(0.0, 1.0),
        servingDescription: top.servingDescription,
        quantity: 1,
        unit: 'serving',
      );
      final nutrition = NutritionInfo(
        calories: top.calories,
        proteinG: top.proteinG,
        carbsG: top.carbsG,
        fatG: top.fatG,
        fiberG: top.fiberG,
        sugarG: top.sugarG,
        sodiumMg: top.sodiumMg,
        per: item,
      );
      return <RecognizedFood>[
        RecognizedFood(
          item: item,
          lookupKey: top.id,
          nutrition: nutrition,
        ),
      ];
    });
  }
}
