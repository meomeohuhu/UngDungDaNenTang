import 'dart:math' as math;
import 'dart:typed_data';

import 'package:image/image.dart' as img;

/// Extracts the exact 24-dimensional HSV + Spatial Center/Outer + Edge
/// descriptor trained by `ml_training/train_vku_ml_models.py`.
class VisualFoodFeatureExtractor {
  const VisualFoodFeatureExtractor._();

  static const int patchSize = 32;
  static const int featureDim = 24;

  /// Decodes [imageBytes], resizes to 32x32 and extracts 24 visual features.
  /// Returns null when [imageBytes] is not a decodable raster image.
  static List<double>? extractFromBytes(Uint8List imageBytes) {
    if (imageBytes.isEmpty) return null;
    final decoded = img.decodeImage(imageBytes);
    if (decoded == null || decoded.width <= 0 || decoded.height <= 0) {
      return null;
    }
    final oriented = img.bakeOrientation(decoded);
    final resized = img.copyResize(
      oriented,
      width: patchSize,
      height: patchSize,
      interpolation: img.Interpolation.average,
    );
    return extractFromImage(resized);
  }

  /// Extracts the 24D feature vector from an already decoded [image].
  static List<double> extractFromImage(img.Image image) {
    final h = image.height;
    final w = image.width;
    final totalPx = (h * w).toDouble();

    final hueBins = List<double>.filled(8, 0.0);
    final satBins = List<double>.filled(4, 0.0);
    final valBins = List<double>.filled(4, 0.0);

    var chromCount = 0.0;
    var centerR = 0.0;
    var centerG = 0.0;
    var centerB = 0.0;
    var centerCount = 0.0;

    var outerR = 0.0;
    var outerG = 0.0;
    var outerB = 0.0;
    var outerCount = 0.0;

    final y0 = h ~/ 4;
    final y1 = (3 * h) ~/ 4;
    final x0 = w ~/ 4;
    final x1 = (3 * w) ~/ 4;

    final lumGrid = List<List<double>>.generate(
      h,
      (_) => List<double>.filled(w, 0.0),
      growable: false,
    );
    var lumSum = 0.0;

    for (var y = 0; y < h; y++) {
      final inCenterY = y >= y0 && y < y1;
      for (var x = 0; x < w; x++) {
        final p = image.getPixel(x, y);
        final r = (p.r.toDouble() / 255.0).clamp(0.0, 1.0);
        final g = (p.g.toDouble() / 255.0).clamp(0.0, 1.0);
        final b = (p.b.toDouble() / 255.0).clamp(0.0, 1.0);

        final maxC = math.max(r, math.max(g, b));
        final minC = math.min(r, math.min(g, b));
        final delta = maxC - minC;

        final val = maxC;
        final sat = maxC > 1e-6 ? delta / maxC : 0.0;

        var hue = 0.0;
        if (delta > 1e-6) {
          if (maxC == r) {
            hue = ((g - b) / delta) % 6.0;
            if (hue < 0) hue += 6.0;
          } else if (maxC == g) {
            hue = ((b - r) / delta) + 2.0;
          } else {
            hue = ((r - g) / delta) + 4.0;
          }
          hue = (hue / 6.0) % 1.0;
          if (hue < 0) hue += 1.0;
        }

        if (sat >= 0.08) {
          final hi = (hue * 8.0).floor().clamp(0, 7);
          hueBins[hi] += 1.0;
          chromCount += 1.0;
        }

        final si = (sat * 4.0).floor().clamp(0, 3);
        satBins[si] += 1.0;

        final vi = (val * 4.0).floor().clamp(0, 3);
        valBins[vi] += 1.0;

        if (inCenterY && x >= x0 && x < x1) {
          centerR += r;
          centerG += g;
          centerB += b;
          centerCount += 1.0;
        } else {
          outerR += r;
          outerG += g;
          outerB += b;
          outerCount += 1.0;
        }

        final lum = 0.299 * r + 0.587 * g + 0.114 * b;
        lumGrid[y][x] = lum;
        lumSum += lum;
      }
    }

    final safeChrom = chromCount > 0 ? chromCount : 1.0;
    for (var i = 0; i < 8; i++) {
      hueBins[i] /= safeChrom;
    }
    for (var i = 0; i < 4; i++) {
      satBins[i] /= totalPx;
      valBins[i] /= totalPx;
    }

    final safeCenter = centerCount > 0 ? centerCount : 1.0;
    final safeOuter = outerCount > 0 ? outerCount : 1.0;

    // Spatial gradient magnitude & luminance std
    var gxSum = 0.0;
    var gxCount = 0;
    for (var y = 0; y < h; y++) {
      for (var x = 0; x < w - 1; x++) {
        gxSum += (lumGrid[y][x + 1] - lumGrid[y][x]).abs();
        gxCount++;
      }
    }

    var gySum = 0.0;
    var gyCount = 0;
    for (var y = 0; y < h - 1; y++) {
      for (var x = 0; x < w; x++) {
        gySum += (lumGrid[y + 1][x] - lumGrid[y][x]).abs();
        gyCount++;
      }
    }

    final gxMean = gxCount > 0 ? gxSum / gxCount : 0.0;
    final gyMean = gyCount > 0 ? gySum / gyCount : 0.0;
    final edgeMean = 0.5 * (gxMean + gyMean);

    final lumMean = lumSum / totalPx;
    var varSum = 0.0;
    for (var y = 0; y < h; y++) {
      for (var x = 0; x < w; x++) {
        final d = lumGrid[y][x] - lumMean;
        varSum += d * d;
      }
    }
    final lumStd = math.sqrt(varSum / totalPx);

    return <double>[
      ...hueBins,
      ...satBins,
      ...valBins,
      centerR / safeCenter,
      centerG / safeCenter,
      centerB / safeCenter,
      outerR / safeOuter,
      outerG / safeOuter,
      outerB / safeOuter,
      edgeMean,
      lumStd,
    ];
  }

  /// Synthesizes a realistic 32x32 PNG sample image for a known dish preset,
  /// enabling instant on-device demo verification on emulators without camera.
  static Uint8List synthesizePresetDishPng({
    required List<double> centerRgb,
    required List<double> outerRgb,
    required List<double> accentRgb,
    double edgeLevel = 0.45,
  }) {
    final canvas = img.Image(width: patchSize, height: patchSize);
    final half = patchSize / 2.0;

    for (var y = 0; y < patchSize; y++) {
      for (var x = 0; x < patchSize; x++) {
        final dy = y - half;
        final dx = x - half;
        final dist = (math.sqrt(dx * dx + dy * dy) / half).clamp(0.0, 1.0);

        var r = (1.0 - dist) * centerRgb[0] + dist * outerRgb[0];
        var g = (1.0 - dist) * centerRgb[1] + dist * outerRgb[1];
        var b = (1.0 - dist) * centerRgb[2] + dist * outerRgb[2];

        // Deterministic garnish blobs + deterministic micro-texture
        final garnish = ((x * 7 + y * 13) % 29) < 4;
        if (garnish) {
          r = 0.65 * accentRgb[0] + 0.35 * r;
          g = 0.65 * accentRgb[1] + 0.35 * g;
          b = 0.65 * accentRgb[2] + 0.35 * b;
        }

        final wave = math.sin(x * 1.7 + y * 2.3) * edgeLevel * 0.16;
        final ri = ((r + wave).clamp(0.0, 1.0) * 255).round();
        final gi = ((g + wave).clamp(0.0, 1.0) * 255).round();
        final bi = ((b + wave).clamp(0.0, 1.0) * 255).round();
        canvas.setPixelRgb(x, y, ri, gi, bi);
      }
    }
    return Uint8List.fromList(img.encodePng(canvas));
  }
}
