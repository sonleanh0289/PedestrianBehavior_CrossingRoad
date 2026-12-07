using System;
using HumanCrossing.Configuration;
using HumanCrossing.Vehicle;

namespace HumanCrossing.Scenarios
{
    public static class ScenarioGenerator
    {
        public static ScenarioSample Generate(ScenarioConfig config, int seed)
        {
            if (config == null)
            {
                throw new ArgumentNullException(nameof(config));
            }

            config.ValidateOrThrow();

            Random random = new Random(seed);
            float speed = Lerp(
                config.MinimumVehicleSpeedMps,
                config.MaximumVehicleSpeedMps,
                random.NextDouble());
            float distance = Lerp(
                config.MinimumSpawnDistance,
                config.MaximumSpawnDistance,
                random.NextDouble());
            VehicleArchetype archetype = (VehicleArchetype)random.Next(
                0,
                VehicleArchetypeCatalog.ArchetypeCount);
            VehicleResponseProfile responseProfile =
                config.SelectResponseProfile(random.NextDouble());

            return new ScenarioSample(
                config.ScenarioId,
                seed,
                speed,
                distance,
                archetype,
                responseProfile);
        }

        private static float Lerp(float minimum, float maximum, double t)
        {
            return minimum + ((maximum - minimum) * (float)t);
        }
    }
}
