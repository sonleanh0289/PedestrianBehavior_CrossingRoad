using UnityEngine;

namespace HumanCrossing.Training
{
    /// <summary>Risk115 prefix, then (eligible, observed coverage, risk) per maneuver.</summary>
    public sealed class PedestrianManeuverObservationV7
    {
        public const int Prefix = PedestrianRiskObservationV7.ObservationSize;
        public const int Size = Prefix + 3 * Rear2ManeuverForecast.OptionCount;
        public const string Schema = "multivehicle133_maneuver_v7";
        public const string Behavior = "PedestrianMultiVehicle133ManeuverV7";
        private readonly Rear2ManeuverForecast predictor = new Rear2ManeuverForecast();
        private readonly Rear2ManeuverEstimate[] estimates = new Rear2ManeuverEstimate[Rear2ManeuverForecast.OptionCount];

        public float[] Build(float[] prefix, Vector3 position, Vector3 velocity, float spawnX)
        {
            var values = new float[Size];
            System.Array.Copy(prefix, values, Prefix);
            Append(prefix, new Vector2(position.x, position.z), new Vector2(velocity.x, velocity.z), spawnX, values, Prefix);
            return values;
        }

        public void Append(float[] prefix, Vector2 position, Vector2 velocity, float spawnX, float[] output, int offset)
        {
            predictor.Evaluate(prefix, position, velocity, spawnX, estimates);
            foreach (Rear2ManeuverEstimate e in estimates)
            {
                output[offset++] = e.Eligible ? 1f : 0f;
                output[offset++] = e.Eligible && e.ObservedCoverage ? 1f : 0f;
                output[offset++] = e.Eligible ? e.Risk : 0f;
            }
        }

        public static bool AreFinite(float[] values)
        {
            if (values == null || values.Length != Size) return false;
            for (int i = 0; i < values.Length; i++)
                if (float.IsNaN(values[i]) || float.IsInfinity(values[i])) return false;
            return true;
        }
    }
}
