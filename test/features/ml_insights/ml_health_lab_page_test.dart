import 'package:flutter_bloc/flutter_bloc.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:vital_up/core/theme/app_theme.dart';
import 'package:vital_up/features/ml_insights/data/datasources/ml_model_asset_loader.dart';
import 'package:vital_up/features/ml_insights/data/repositories/on_device_ml_repository_impl.dart';
import 'package:vital_up/features/ml_insights/domain/usecases/classify_food_on_device.dart';
import 'package:vital_up/features/ml_insights/domain/usecases/predict_health_readiness.dart';
import 'package:vital_up/features/ml_insights/presentation/cubit/ml_insights_cubit.dart';
import 'package:vital_up/features/ml_insights/presentation/pages/ml_health_lab_page.dart';
import 'package:vital_up/features/vita/domain/entities/health_snapshot.dart';

import '../../helpers/pump_app.dart';

Future<MlInsightsCubit> _buildLoadedCubit(WidgetTester tester) async {
  final loader = MlModelAssetLoader();
  final repo = OnDeviceMlRepositoryImpl(loader: loader);
  final cubit = MlInsightsCubit(
    predictHealthReadiness: PredictHealthReadiness(repo),
    classifyFoodOnDevice: ClassifyFoodOnDevice(repo),
    repository: repo,
    snapshotLoader: () async => HealthSnapshot(
      takenAt: DateTime(2026, 12, 15, 12),
      profile: const ProfileSnapshot(
        age: 21,
        gender: 'male',
        weightKg: 65.0,
        heightCm: 171.0,
      ),
      mealsToday: 2,
      caloriesToday: 1450,
      calorieGoal: 2050,
      mealsThisWeek: 18,
      daysWithMealsThisWeek: 6,
      avgCaloriesPerDay: 1980,
      sleepLastNightHours: 7.4,
      sleepAvgHours: 7.3,
      sleepNightsLogged: 6,
      waterTodayMl: 1900,
      waterGoalMl: 2400,
      tracksWater: true,
      screenTimeTodayMinutes: 210,
      stepsToday: 7800,
      workoutsThisWeek: 3,
      activeMinutesThisWeek: 140,
    ),
  );
  await tester.runAsync(cubit.load);
  return cubit;
}

void main() {
  testWidgets(
    'ML health lab fits small screens at 1.0 and 1.5x text in light & dark',
    (tester) async {
      for (final theme in [AppTheme.lightTheme, AppTheme.darkTheme]) {
        for (final scale in [1.0, kMaxTextScale]) {
          final cubit = await _buildLoadedCubit(tester);
          addTearDown(cubit.close);
          await pumpPage(
            tester,
            BlocProvider.value(value: cubit, child: const MlHealthLabPage()),
            textScale: scale,
            theme: theme,
          );
          await settle(tester);

          expect(
            takeAllExceptions(tester),
            isEmpty,
            reason: 'Health ML tab scale $scale ${theme.brightness.name}',
          );
          expect(
            truncatedTexts(tester),
            isEmpty,
            reason: 'Health ML tab scale $scale ${theme.brightness.name}',
          );
          expect(find.text('ML health lab'), findsOneWidget);

          // Check Food ML tab layout as well.
          await tester.tap(find.text('Food ML'));
          await settle(tester);
          expect(
            takeAllExceptions(tester),
            isEmpty,
            reason: 'Food ML tab scale $scale ${theme.brightness.name}',
          );
          expect(
            truncatedTexts(tester),
            isEmpty,
            reason: 'Food ML tab scale $scale ${theme.brightness.name}',
          );
        }
      }
    },
  );

  testWidgets(
    'switching scenarios and food samples updates on-device ML predictions',
    (tester) async {
      final cubit = await _buildLoadedCubit(tester);
      addTearDown(cubit.close);

      await pumpPage(
        tester,
        BlocProvider.value(value: cubit, child: const MlHealthLabPage()),
      );
      await settle(tester);

      final initialScore = cubit.state.healthPrediction!.readinessScore;

      await tester.tap(find.text('High strain'));
      await settle(tester);
      final strainedScore = cubit.state.healthPrediction!.readinessScore;
      expect(strainedScore, lessThan(initialScore));

      // Switch to Food ML tab and run a preset dish through the neural model.
      await tester.tap(find.text('Food ML'));
      await settle(tester);
      expect(find.text('Offline visual food classifier'), findsOneWidget);

      await tester.ensureVisible(find.text('Salmon'));
      await tester.tap(find.text('Salmon'));
      await settle(tester);

      expect(
        cubit.state.foodResult!.topCandidate!.label,
        'Ca Hoi Ap Chao',
      );
      expect(
        find.textContaining('Pan-Seared Salmon'),
        findsWidgets,
      );
    },
  );
}
