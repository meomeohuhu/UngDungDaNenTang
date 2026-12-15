import 'dart:convert';

import 'package:flutter/services.dart';
import 'package:vital_up/features/ml_insights/data/engine/neural_tensor_math.dart';

/// Parsed, immutable neural model bundle loaded from `assets/ml/`.
class LoadedMlBundle {
  final Map<String, dynamic> metrics;
  final List<String> healthFeatureNames;
  final List<String> healthClassLabels;
  final List<double> healthMean;
  final List<double> healthScale;
  final List<DenseLayer> healthClassifierLayers;
  final List<DenseLayer> healthRegressorLayers;

  final List<double> foodMean;
  final List<double> foodScale;
  final List<DenseLayer> foodClassifierLayers;
  final List<Map<String, dynamic>> foodClasses;

  final List<double> weightMean;
  final List<double> weightScale;
  final List<double> weightCoef;
  final double weightIntercept;
  final bool tfliteVerified;

  const LoadedMlBundle({
    required this.metrics,
    required this.healthFeatureNames,
    required this.healthClassLabels,
    required this.healthMean,
    required this.healthScale,
    required this.healthClassifierLayers,
    required this.healthRegressorLayers,
    required this.foodMean,
    required this.foodScale,
    required this.foodClassifierLayers,
    required this.foodClasses,
    required this.weightMean,
    required this.weightScale,
    required this.weightCoef,
    required this.weightIntercept,
    required this.tfliteVerified,
  });

  String get version => metrics['version'] as String? ?? '1.0.0';

  factory LoadedMlBundle.fromJson(
    Map<String, dynamic> json, {
    required bool tfliteVerified,
  }) {
    List<double> doubles(Object? list) => (list as List<dynamic>)
        .map((v) => (v as num).toDouble())
        .toList(growable: false);

    List<DenseLayer> layers(Object? list) => (list as List<dynamic>)
        .map((e) => DenseLayer.fromJson(Map<String, dynamic>.from(e as Map)))
        .toList(growable: false);

    final health = Map<String, dynamic>.from(json['health_model'] as Map);
    final food = Map<String, dynamic>.from(json['food_model'] as Map);
    final weight = Map<String, dynamic>.from(json['weight_model'] as Map);

    return LoadedMlBundle(
      metrics: Map<String, dynamic>.from(json['metrics'] as Map? ?? const {}),
      healthFeatureNames: (health['feature_names'] as List<dynamic>)
          .map((e) => e.toString())
          .toList(growable: false),
      healthClassLabels: (health['class_labels'] as List<dynamic>)
          .map((e) => e.toString())
          .toList(growable: false),
      healthMean: doubles(health['scaler_mean']),
      healthScale: doubles(health['scaler_scale']),
      healthClassifierLayers: layers(health['classifier_layers']),
      healthRegressorLayers: layers(health['regressor_layers']),
      foodMean: doubles(food['scaler_mean']),
      foodScale: doubles(food['scaler_scale']),
      foodClassifierLayers: layers(food['classifier_layers']),
      foodClasses: (food['classes'] as List<dynamic>)
          .map((e) => Map<String, dynamic>.from(e as Map))
          .toList(growable: false),
      weightMean: doubles(weight['scaler_mean']),
      weightScale: doubles(weight['scaler_scale']),
      weightCoef: doubles(weight['weights']),
      weightIntercept: (weight['intercept'] as num).toDouble(),
      tfliteVerified: tfliteVerified,
    );
  }
}

/// Loads and caches the trained TFLite & JSON neural tensor assets.
class MlModelAssetLoader {
  static const String jsonAssetPath = 'assets/ml/vku_ml_models.json';
  static const String healthTflitePath = 'assets/ml/vku_health_readiness.tflite';
  static const String foodTflitePath = 'assets/ml/vku_food_classifier.tflite';

  final AssetBundle _bundle;
  LoadedMlBundle? _cached;

  MlModelAssetLoader({AssetBundle? bundle}) : _bundle = bundle ?? rootBundle;

  Future<LoadedMlBundle> load() async {
    final existing = _cached;
    if (existing != null) return existing;

    final rawJson = await _bundle.loadString(jsonAssetPath);
    final decoded = jsonDecode(rawJson) as Map<String, dynamic>;
    final verified = await _verifyTfliteHeaders();
    final loaded = LoadedMlBundle.fromJson(decoded, tfliteVerified: verified);
    _cached = loaded;
    return loaded;
  }

  /// Verifies the standard FlatBuffer 'TFL3' magic identifier at bytes [4..8].
  Future<bool> _verifyTfliteHeaders() async {
    try {
      for (final path in [healthTflitePath, foodTflitePath]) {
        final data = await _bundle.load(path);
        if (data.lengthInBytes < 12) return false;
        final magic = String.fromCharCodes([
          data.getUint8(4),
          data.getUint8(5),
          data.getUint8(6),
          data.getUint8(7),
        ]);
        if (magic != 'TFL3') return false;
      }
      return true;
    } catch (_) {
      return false;
    }
  }
}
