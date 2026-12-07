using System;
using HumanCrossing.Configuration;
using HumanCrossing.Scenarios;
using HumanCrossing.Vehicle;

namespace HumanCrossing.Training
{
    /// <summary>Separate, fixed-speed diagnostic suite. Not a training curriculum.</summary>
    public static class InteractionTestSuite
    {
        public const int Version = 1, EpisodeCount = 20, BaseSeed = 40600;
        // One sedan/SUV/truck/container per profile. Search only seeds: do not
        // alter the production sampler or substitute another vehicle after spawn.
        public static int SeedForEpisode(int index, ScenarioConfig config)
        {
            if (index < 0 || index >= EpisodeCount) throw new ArgumentOutOfRangeException(nameof(index));
            var archetype = (VehicleArchetype)(index / 5);
            int start = BaseSeed + index * 1009;
            for (int offset=0;offset<1000;offset++)
                if (ScenarioGenerator.Generate(config,start+offset).vehicleArchetype == archetype) return start+offset;
            throw new InvalidOperationException("Could not find a deterministic archetype seed");
        }
        public static TrafficTestProfile[] Profiles() => new[] {
            Make("Near_30", 30f, 3f, 8f, VehicleResponseProfile.NonReactive),
            Make("Conflict_45", 45f, 4.5f, 8f, VehicleResponseProfile.NonReactive),
            Make("Fast_60", 60f, 3.5f, 7.5f, VehicleResponseProfile.NonReactive),
            Make("Gap_Control", 30f, 7.5f, 12f, VehicleResponseProfile.NonReactive),
            Make("Yield_45", 45f, 4.5f, 9f, VehicleResponseProfile.YieldStop)
        };
        private static TrafficTestProfile Make(string name, float speed, float eta, float interval, VehicleResponseProfile response)
            => new TrafficTestProfile { name=name, minimumKmh=speed, maximumKmh=speed,
                minimumSpawnMeters=20f, maximumSpawnMeters=70f, intervalSeconds=interval, capacity=3,
                initialFrontArrivalSeconds=eta, overrideVehicleResponse=true, vehicleResponse=response };
    }
}
