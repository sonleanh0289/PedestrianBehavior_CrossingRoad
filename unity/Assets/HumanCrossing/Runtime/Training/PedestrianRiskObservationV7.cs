using System;
using System.Collections.Generic;
using UnityEngine;

namespace HumanCrossing.Training
{
    // Use the same pre-decision, normalized vehicle fields in BC and Unity.
    // Do not decode TTC, replay future positions or the target action.
    public static class PedestrianRiskObservationV7
    {
        public const int VehicleSize = 13;
        public const int FacingIndex = PedestrianObservationBuilderV7.EgoSize + PedestrianObservationBuilderV7.MaxVehicles * VehicleSize;
        public const int RiskIndex = FacingIndex + 2;
        public const int ObservationSize = RiskIndex + 4;
        public const string SchemaId = "multivehicle115_forecast_risk_v7";
        public const string BehaviorName = "PedestrianMultiVehicle115RiskV7";
        private const float Saturated = .999999f;

        public static float[] Build(float[] facingObservation)
        {
            if (!PedestrianObservationBuilderV7.AreFinite(facingObservation, true))
                throw new ArgumentException("Expected a finite Facing127 snapshot.", nameof(facingObservation));
            var result = new float[ObservationSize];
            Array.Copy(facingObservation, result, PedestrianObservationBuilderV7.EgoSize);
            var vehicles = new List<CrossingRiskVehicle>(PedestrianObservationBuilderV7.MaxVehicles);
            bool valid = facingObservation[2] < Saturated;
            for (int i = 0; i < PedestrianObservationBuilderV7.MaxVehicles; i++)
            {
                int src = PedestrianObservationBuilderV7.EgoSize + i * PedestrianObservationBuilderV7.VehicleSize;
                int dst = PedestrianObservationBuilderV7.EgoSize + i * VehicleSize;
                Array.Copy(facingObservation, src, result, dst, VehicleSize);
                if (facingObservation[src] <= .5f) continue;
                if (Mathf.Abs(facingObservation[src+1]) >= Saturated || Mathf.Abs(facingObservation[src+2]) >= Saturated ||
                    Mathf.Abs(facingObservation[src+4]) >= Saturated || Mathf.Abs(facingObservation[src+5]) >= Saturated ||
                    facingObservation[src+9] <= .5f)
                {
                    valid = false;
                    continue;
                }
                vehicles.Add(new CrossingRiskVehicle(i,
                    new Vector2(facingObservation[src+1], facingObservation[src+2]) * 100f,
                    new Vector2(facingObservation[src+4], facingObservation[src+5]) * 30f,
                    new Vector2(facingObservation[src+7], facingObservation[src+8]),
                    facingObservation[src+11] * 2.5f, facingObservation[src+12] * 12f));
            }
            Array.Copy(facingObservation, PedestrianObservationBuilderV7.ObservationSize, result, FacingIndex, 2);
            Vector2 delta = new Vector2(facingObservation[0], facingObservation[1]) * (facingObservation[2] * 20f);
            WriteForecast(result, RiskIndex, delta, 0f, vehicles, valid);
            WriteForecast(result, RiskIndex+2, delta, .75f, vehicles, valid);
            return result;
        }

        private static void WriteForecast(float[] output, int index, Vector2 goal, float wait,
            List<CrossingRiskVehicle> vehicles, bool valid)
        {
            var risk = CrossingForecastRisk.Evaluate(new CrossingRiskPlan(Vector2.zero, goal, 1.4f, wait, 8f, .34f, 1f), vehicles);
            output[index] = risk.Risk;
            output[index+1] = valid && risk.CoversPlan ? 1f : 0f;
        }

        public static bool AreFinite(float[] values)
        {
            if (values == null || values.Length != ObservationSize) return false;
            foreach (float v in values) if (float.IsNaN(v) || float.IsInfinity(v)) return false;
            return true;
        }
    }

    /// <summary>Risk115 plus an episode-level pedestrian profile, without changing the forecast.</summary>
    public static class PedestrianRiskAlphaObservationV7
    {
        public const int SchemaVersion = 10;
        public const int AlphaIndex = PedestrianRiskObservationV7.ObservationSize;
        public const int ObservationSize = AlphaIndex + 1;
        public const float DefaultAlpha = .5f;
        public const string SchemaId = "multivehicle116_forecast_risk_alpha_v7";
        public const string BehaviorName = "PedestrianMultiVehicle116RiskAlphaV7";

        public static bool IsValidAlpha(float alpha) => alpha >= 0f && alpha <= 1f;

        public static float[] Build(float[] risk, float alpha)
        {
            if (!PedestrianRiskObservationV7.AreFinite(risk))
                throw new ArgumentException("Expected a finite Risk115 observation.", nameof(risk));
            if (!IsValidAlpha(alpha)) throw new ArgumentOutOfRangeException(nameof(alpha));
            var result = new float[ObservationSize];
            Array.Copy(risk, result, AlphaIndex);
            result[AlphaIndex] = alpha;
            return result;
        }

        public static bool AreFinite(float[] values)
        {
            if (values == null || values.Length != ObservationSize || !IsValidAlpha(values[AlphaIndex])) return false;
            foreach (float v in values) if (float.IsNaN(v) || float.IsInfinity(v)) return false;
            return true;
        }
    }
}
