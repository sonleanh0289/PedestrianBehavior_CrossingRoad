using System;
using HumanCrossing.Vehicle;

namespace HumanCrossing.Scenarios
{
    [Serializable]
    public struct ScenarioSample
    {
        public string scenarioId;
        public int randomSeed;
        public float vehicleSpeedMps;
        public float spawnDistance;
        public float estimatedArrivalSeconds;
        public VehicleArchetype vehicleArchetype;
        public VehicleDimensions vehicleDimensions;
        public VehicleResponseProfile vehicleResponseProfile;

        public ScenarioSample(
            string id,
            int seed,
            float speedMps,
            float distance,
            VehicleArchetype archetype,
            VehicleResponseProfile responseProfile =
                VehicleResponseProfile.NonReactive)
        {
            scenarioId = id;
            randomSeed = seed;
            vehicleSpeedMps = speedMps;
            spawnDistance = distance;
            estimatedArrivalSeconds = distance / speedMps;
            vehicleArchetype = archetype;
            vehicleDimensions =
                VehicleArchetypeCatalog.GetDimensions(archetype);
            vehicleResponseProfile = responseProfile;
        }
    }
}
