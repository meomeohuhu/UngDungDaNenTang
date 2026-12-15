import 'dart:math' as math;

/// Dense layer representation deserialized from the trained model bundle.
class DenseLayer {
  /// Shape: [inputDim][outputDim].
  final List<List<double>> weights;
  final List<double> bias;
  final String activation;

  const DenseLayer({
    required this.weights,
    required this.bias,
    required this.activation,
  });

  factory DenseLayer.fromJson(Map<String, dynamic> json) {
    final rawWeights = json['weights'] as List<dynamic>;
    final weights = rawWeights
        .map(
          (row) => (row as List<dynamic>)
              .map((v) => (v as num).toDouble())
              .toList(growable: false),
        )
        .toList(growable: false);
    final bias = (json['bias'] as List<dynamic>)
        .map((v) => (v as num).toDouble())
        .toList(growable: false);
    return DenseLayer(
      weights: weights,
      bias: bias,
      activation: (json['activation'] as String? ?? 'linear').toLowerCase(),
    );
  }

  List<double> forward(List<double> input) {
    final outDim = bias.length;
    final inDim = weights.length;
    final pre = List<double>.from(bias, growable: false);
    for (var i = 0; i < inDim; i++) {
      final xi = input[i];
      if (xi == 0) continue;
      final row = weights[i];
      for (var j = 0; j < outDim; j++) {
        pre[j] += xi * row[j];
      }
    }
    return switch (activation) {
      'relu' => [
        for (final v in pre) v > 0 ? v : 0.0,
      ],
      'softmax' => NeuralTensorMath.softmax(pre),
      'sigmoid' => [
        for (final v in pre) 1.0 / (1.0 + math.exp(-v.clamp(-40.0, 40.0))),
      ],
      _ => pre,
    };
  }
}

/// Pure-Dart tensor and MLP inference primitives (zero external native FFI).
class NeuralTensorMath {
  const NeuralTensorMath._();

  /// Z-score standardization matching `sklearn.preprocessing.StandardScaler`.
  static List<double> standardize(
    List<double> x,
    List<double> mean,
    List<double> scale,
  ) {
    final out = List<double>.filled(x.length, 0.0);
    for (var i = 0; i < x.length; i++) {
      final s = scale[i] == 0 ? 1.0 : scale[i];
      out[i] = (x[i] - mean[i]) / s;
    }
    return out;
  }

  /// Numerically stable softmax over logits.
  static List<double> softmax(List<double> logits) {
    if (logits.isEmpty) return const [];
    var maxLogit = logits.first;
    for (var i = 1; i < logits.length; i++) {
      if (logits[i] > maxLogit) maxLogit = logits[i];
    }
    var sum = 0.0;
    final exps = List<double>.filled(logits.length, 0.0);
    for (var i = 0; i < logits.length; i++) {
      final e = math.exp((logits[i] - maxLogit).clamp(-60.0, 60.0));
      exps[i] = e;
      sum += e;
    }
    if (sum <= 0) {
      final uniform = 1.0 / logits.length;
      return List<double>.filled(logits.length, uniform);
    }
    return [for (final e in exps) e / sum];
  }

  /// Runs a full multi-layer perceptron forward pass.
  static List<double> forwardMlp(List<double> input, List<DenseLayer> layers) {
    var activation = input;
    for (final layer in layers) {
      activation = layer.forward(activation);
    }
    return activation;
  }

  /// Linear / Ridge regression dot product `w^T * x + b`.
  static double forwardLinear(
    List<double> standardizedInput,
    List<double> weights,
    double intercept,
  ) {
    var acc = intercept;
    final n = math.min(standardizedInput.length, weights.length);
    for (var i = 0; i < n; i++) {
      acc += standardizedInput[i] * weights[i];
    }
    return acc;
  }
}
