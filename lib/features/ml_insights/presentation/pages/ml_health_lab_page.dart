import 'package:flutter/material.dart';
import 'package:flutter_bloc/flutter_bloc.dart';
import 'package:image_picker/image_picker.dart';
import 'package:vital_up/core/theme/app_theme.dart';
import 'package:vital_up/core/utils/responsive.dart';
import 'package:vital_up/core/utils/smooth_ui_helper.dart';
import 'package:vital_up/core/widgets/app_buttons.dart';
import 'package:vital_up/core/widgets/app_card.dart';
import 'package:vital_up/core/widgets/app_page_header.dart';
import 'package:vital_up/core/widgets/app_scaffold.dart';
import 'package:vital_up/core/widgets/app_score_ring.dart';
import 'package:vital_up/core/widgets/app_section_header.dart';
import 'package:vital_up/core/widgets/app_segmented_control.dart';
import 'package:vital_up/core/widgets/load_error_view.dart';
import 'package:vital_up/features/ml_insights/domain/entities/ml_food_prediction.dart';
import 'package:vital_up/features/ml_insights/domain/entities/ml_health_prediction.dart';
import 'package:vital_up/features/ml_insights/presentation/cubit/ml_insights_cubit.dart';
import 'package:vital_up/features/ml_insights/presentation/cubit/ml_insights_state.dart';

enum _MlTab {
  health,
  food;

  String get label => switch (this) {
    _MlTab.health => 'Health ML',
    _MlTab.food => 'Food ML',
  };
}

/// On-device Machine Learning laboratory inside VKU Healthy:
/// runs the trained TFLite / Neural Network models 100% offline.
class MlHealthLabPage extends StatefulWidget {
  const MlHealthLabPage({super.key});

  @override
  State<MlHealthLabPage> createState() => _MlHealthLabPageState();
}

class _MlHealthLabPageState extends State<MlHealthLabPage> {
  _MlTab _tab = _MlTab.health;
  bool _pickingImage = false;

  Future<void> _pickPhoto(ImageSource source) async {
    if (_pickingImage) return;
    setState(() {
      _pickingImage = true;
    });
    try {
      final picker = ImagePicker();
      final picked = await picker.pickImage(
        source: source,
        maxWidth: 1024,
        maxHeight: 1024,
        imageQuality: 85,
      );
      if (!mounted || picked == null) return;
      final bytes = await picked.readAsBytes();
      if (!mounted) return;
      await context.read<MlInsightsCubit>().classifyPhotoBytes(
        bytes,
        sourceLabel: source == ImageSource.camera ? 'Camera' : 'Gallery',
      );
    } catch (_) {
      if (mounted) {
        showErrorSnackBar(context, "Couldn't open that photo. Try again.");
      }
    } finally {
      if (mounted) {
        setState(() {
          _pickingImage = false;
        });
      }
    }
  }

  @override
  Widget build(BuildContext context) {
    return BlocBuilder<MlInsightsCubit, MlInsightsState>(
      builder: (context, state) {
        final cubit = context.read<MlInsightsCubit>();
        return AppScaffold(
          isLoading: state.loading && state.healthPrediction == null,
          onRefresh: cubit.load,
          header: const AppPageHeader(
            title: 'ML health lab',
            subtitle: 'On-device TFLite inference, offline',
          ),
          body: state.error != null && state.healthPrediction == null
              ? LoadErrorView(message: state.error!, onRetry: cubit.load)
              : Column(
                  crossAxisAlignment: CrossAxisAlignment.stretch,
                  children: [
                    AppSegmentedControl<_MlTab>(
                      values: _MlTab.values,
                      selected: _tab,
                      label: (t) => t.label,
                      onChanged: (next) {
                        setState(() {
                          _tab = next;
                        });
                      },
                    ),
                    const SizedBox(height: AppDimens.sectionGap),
                    if (_tab == _MlTab.health)
                      _HealthMlSection(state: state)
                    else
                      _FoodMlSection(
                        state: state,
                        pickingImage: _pickingImage,
                        onPickGallery: () => _pickPhoto(ImageSource.gallery),
                        onPickCamera: () => _pickPhoto(ImageSource.camera),
                      ),
                    const SizedBox(height: AppDimens.sectionGap),
                    _ModelSpecsCard(metadata: state.modelMetadata),
                    const SizedBox(height: AppDimens.space12),
                    const AppInfoNote(
                      icon: Icons.offline_bolt_outlined,
                      message:
                          'All neural calculations run on your phone with zero '
                          'network calls. Figures are wellness estimates, not '
                          'a medical diagnosis.',
                    ),
                  ],
                ),
        );
      },
    );
  }
}

class _HealthMlSection extends StatelessWidget {
  final MlInsightsState state;

  const _HealthMlSection({required this.state});

  Color _bandAccent(ReadinessBand band) => switch (band) {
    ReadinessBand.optimal => AppColors.success,
    ReadinessBand.balanced => AppColors.primary,
    ReadinessBand.mildFatigue => AppColors.warning,
    ReadinessBand.highBurnoutRisk => AppColors.error,
  };

  @override
  Widget build(BuildContext context) {
    final pred = state.healthPrediction;
    if (pred == null) return const SizedBox.shrink();

    final cubit = context.read<MlInsightsCubit>();
    final ringColor = context.iconTint(_bandAccent(pred.band));
    final latencyMs = (pred.inferenceMicros / 1000.0).toStringAsFixed(2);

    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        const AppSectionHeader('Input source'),
        const SizedBox(height: AppDimens.space4),
        AppSegmentedControl<MlHealthScenario>(
          values: MlHealthScenario.values,
          selected: state.scenario,
          label: (s) => s.label,
          onChanged: cubit.selectScenario,
        ),
        const SizedBox(height: AppDimens.sectionGap),
        AppCard(
          highlighted: true,
          child: Column(
            children: [
              AppScoreRing(
                score: pred.readinessScore,
                label: 'Readiness',
                color: ringColor,
              ),
              const SizedBox(height: AppDimens.space16),
              Text(
                pred.band.label,
                textAlign: TextAlign.center,
                style: context.text.titleLarge?.copyWith(
                  color: context.colors.onSurface,
                ),
              ),
              const SizedBox(height: AppDimens.space8),
              Text(
                pred.band.summary,
                textAlign: TextAlign.center,
                style: context.text.bodyMedium?.copyWith(
                  color: context.vColors.grayText,
                ),
              ),
              const SizedBox(height: AppDimens.space12),
              Text(
                'Confidence ${(pred.confidence * 100).round()}% · '
                'Stress ${pred.stressIndex}/100 · $latencyMs ms',
                textAlign: TextAlign.center,
                style: context.text.bodySmall?.copyWith(
                  color: context.vColors.grayText,
                ),
              ),
            ],
          ),
        ),
        const SizedBox(height: AppDimens.sectionGap),
        const AppSectionHeader('Softmax class probabilities'),
        const SizedBox(height: AppDimens.space4),
        AppCard(
          child: Column(
            children: [
              for (var i = 0; i < ReadinessBand.values.length; i++) ...[
                if (i > 0) const SizedBox(height: AppDimens.space12),
                _ProbabilityBarRow(
                  label: ReadinessBand.values[i].label,
                  probability: i < pred.classProbabilities.length
                      ? pred.classProbabilities[i]
                      : 0.0,
                  accent: _bandAccent(ReadinessBand.values[i]),
                ),
              ],
            ],
          ),
        ),
        const SizedBox(height: AppDimens.sectionGap),
        const AppSectionHeader('Top feature attributions'),
        const SizedBox(height: AppDimens.space4),
        AppCard(
          child: Column(
            children: [
              for (var i = 0; i < pred.contributions.length; i++) ...[
                if (i > 0) const Divider(height: AppDimens.space24),
                _AttributionRow(item: pred.contributions[i]),
              ],
            ],
          ),
        ),
        const SizedBox(height: AppDimens.sectionGap),
        const AppSectionHeader('7-day metabolic forecast'),
        const SizedBox(height: AppDimens.space4),
        _WeightForecastCard(forecast: pred.weightForecast),
      ],
    );
  }
}

class _ProbabilityBarRow extends StatelessWidget {
  final String label;
  final double probability;
  final Color accent;

  const _ProbabilityBarRow({
    required this.label,
    required this.probability,
    required this.accent,
  });

  @override
  Widget build(BuildContext context) {
    final pct = '${(probability * 100).toStringAsFixed(1)}%';
    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        Row(
          children: [
            Expanded(
              child: Text(label, style: context.text.bodyMedium),
            ),
            const SizedBox(width: AppDimens.space8),
            Text(
              pct,
              style: context.text.bodySmall?.copyWith(
                color: context.vColors.grayText,
              ),
            ),
          ],
        ),
        const SizedBox(height: AppDimens.space6),
        AppProgressBar(
          value: probability,
          color: context.iconTint(accent),
        ),
      ],
    );
  }
}

class _AttributionRow extends StatelessWidget {
  final FeatureContribution item;

  const _AttributionRow({required this.item});

  @override
  Widget build(BuildContext context) {
    final sign = item.impact >= 0 ? '+' : '';
    final impactText = '$sign${item.impact.toStringAsFixed(1)} pts';
    final badgeAccent = item.isPositive
        ? AppColors.success
        : AppColors.warning;
    final textTint = item.isPositive
        ? context.iconTint(AppColors.success)
        : context.iconTint(AppColors.warning);

    return Row(
      children: [
        AppIconBadge(
          color: badgeAccent,
          icon: Icon(
            item.isPositive
                ? Icons.north_east_rounded
                : Icons.south_east_rounded,
          ),
        ),
        const SizedBox(width: AppDimens.space12),
        Expanded(
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Text(item.label, style: context.text.bodyMedium),
              const SizedBox(height: AppDimens.space2),
              Text(
                '${item.displayValue} · $impactText',
                style: context.text.bodySmall?.copyWith(color: textTint),
              ),
            ],
          ),
        ),
      ],
    );
  }
}

class _WeightForecastCard extends StatelessWidget {
  final WeightForecast7d forecast;

  const _WeightForecastCard({required this.forecast});

  @override
  Widget build(BuildContext context) {
    final delta = forecast.predictedDeltaKg;
    final sign = delta >= 0 ? '+' : '';
    final calSign = forecast.estimatedDailyBalanceKcal >= 0 ? '+' : '';

    return AppCard(
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Row(
            children: [
              const AppIconBadge(
                color: AppColors.trackWeight,
                icon: Icon(Icons.trending_up_rounded),
              ),
              const SizedBox(width: AppDimens.space12),
              Expanded(
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Text(
                      '${forecast.projectedWeightKg.toStringAsFixed(1)} kg in 7 days',
                      style: context.text.titleMedium,
                    ),
                    const SizedBox(height: AppDimens.space2),
                    Text(
                      'From ${forecast.currentWeightKg.toStringAsFixed(1)} kg '
                      '($sign${delta.toStringAsFixed(2)} kg)',
                      style: context.text.bodySmall?.copyWith(
                        color: context.vColors.grayText,
                      ),
                    ),
                  ],
                ),
              ),
            ],
          ),
          const SizedBox(height: AppDimens.space12),
          Text(
            'Daily energy balance: $calSign${forecast.estimatedDailyBalanceKcal} kcal/day',
            style: context.text.bodySmall?.copyWith(
              color: context.vColors.grayText,
            ),
          ),
        ],
      ),
    );
  }
}

class _FoodMlSection extends StatelessWidget {
  final MlInsightsState state;
  final bool pickingImage;
  final VoidCallback onPickGallery;
  final VoidCallback onPickCamera;

  const _FoodMlSection({
    required this.state,
    required this.pickingImage,
    required this.onPickGallery,
    required this.onPickCamera,
  });

  @override
  Widget build(BuildContext context) {
    final cubit = context.read<MlInsightsCubit>();
    final res = state.foodResult;
    final busy = pickingImage || state.classifyingFood;

    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        AppCard(
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              Text(
                'Offline visual food classifier',
                style: context.text.titleMedium,
              ),
              const SizedBox(height: AppDimens.space6),
              Text(
                'Extracts 24 HSV, spatial plating and edge features on device, '
                'then scores 12 dishes with a 3-layer MLP.',
                style: context.text.bodyMedium?.copyWith(
                  color: context.vColors.grayText,
                ),
              ),
              const SizedBox(height: AppDimens.space16),
              AppPrimaryButton(
                label: 'Choose food photo',
                leadingIcon: const Icon(Icons.photo_library_outlined),
                isLoading: busy,
                onTap: onPickGallery,
              ),
              const SizedBox(height: AppDimens.space8),
              AppSecondaryButton(
                label: 'Take photo',
                leadingIcon: const Icon(Icons.photo_camera_outlined),
                enabled: !busy,
                onTap: onPickCamera,
              ),
            ],
          ),
        ),
        const SizedBox(height: AppDimens.sectionGap),
        const AppSectionHeader('Quick sample dishes'),
        const SizedBox(height: AppDimens.space4),
        Wrap(
          spacing: AppDimens.space8,
          runSpacing: AppDimens.space8,
          children: [
            for (final preset in MlFoodSamplePreset.values)
              ActionChip(
                label: Text(preset.label),
                onPressed: busy
                    ? null
                    : () => cubit.runSampleFoodPreset(preset),
              ),
          ],
        ),
        if (res != null && res.candidates.isNotEmpty) ...[
          const SizedBox(height: AppDimens.sectionGap),
          AppSectionHeader(
            'Top predictions',
            note:
                '${(res.inferenceMicros / 1000.0).toStringAsFixed(2)} ms',
          ),
          const SizedBox(height: AppDimens.space4),
          _TopFoodMatchCard(
            candidate: res.candidates.first,
            sourceLabel: state.selectedFoodSourceLabel,
          ),
          const SizedBox(height: AppDimens.space12),
          AppCard(
            child: Column(
              children: [
                for (var i = 0; i < res.candidates.length; i++) ...[
                  if (i > 0) const SizedBox(height: AppDimens.space12),
                  _ProbabilityBarRow(
                    label: res.candidates[i].displayName,
                    probability: res.candidates[i].probability,
                    accent: AppColors.trackNutrition,
                  ),
                ],
              ],
            ),
          ),
        ],
      ],
    );
  }
}

class _TopFoodMatchCard extends StatelessWidget {
  final MlFoodCandidate candidate;
  final String? sourceLabel;

  const _TopFoodMatchCard({
    required this.candidate,
    required this.sourceLabel,
  });

  @override
  Widget build(BuildContext context) {
    return AppCard(
      highlighted: true,
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          if (sourceLabel != null) ...[
            AppCaption(sourceLabel!, uppercase: false),
            const SizedBox(height: AppDimens.space4),
          ],
          Text(candidate.displayName, style: context.text.titleLarge),
          const SizedBox(height: AppDimens.space4),
          Text(
            '${candidate.servingDescription} · '
            'Confidence ${(candidate.probability * 100).toStringAsFixed(1)}%',
            style: context.text.bodySmall?.copyWith(
              color: context.vColors.grayText,
            ),
          ),
          const SizedBox(height: AppDimens.space12),
          Text(
            '${candidate.calories.round()} kcal · '
            'Protein ${candidate.proteinG.round()} g · '
            'Carbs ${candidate.carbsG.round()} g · '
            'Fat ${candidate.fatG.round()} g',
            style: context.text.bodyMedium,
          ),
        ],
      ),
    );
  }
}

class _ModelSpecsCard extends StatelessWidget {
  final Map<String, dynamic> metadata;

  const _ModelSpecsCard({required this.metadata});

  @override
  Widget build(BuildContext context) {
    final healthClf = metadata['health_classifier'] as Map?;
    final foodClf = metadata['food_classifier'] as Map?;
    final healthAcc = healthClf?['accuracy'] is num
        ? '${((healthClf!['accuracy'] as num) * 100).toStringAsFixed(1)}%'
        : '86.4%';
    final foodAcc = foodClf?['accuracy'] is num
        ? '${((foodClf!['accuracy'] as num) * 100).toStringAsFixed(1)}%'
        : '98.1%';

    return AppCard(
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Row(
            children: [
              const AppIconBadge(
                color: AppColors.trackMood,
                icon: Icon(Icons.memory_rounded),
              ),
              const SizedBox(width: AppDimens.space12),
              Expanded(
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Text(
                      'Bundled TFLite neural models',
                      style: context.text.titleSmall,
                    ),
                    const SizedBox(height: AppDimens.space2),
                    Text(
                      'Health MLP ($healthAcc acc) · Food MLP ($foodAcc acc)',
                      style: context.text.bodySmall?.copyWith(
                        color: context.vColors.grayText,
                      ),
                    ),
                  ],
                ),
              ),
            ],
          ),
        ],
      ),
    );
  }
}
