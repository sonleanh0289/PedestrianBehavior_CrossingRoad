using System;
using HumanCrossing.Scenarios;
using UnityEngine;

namespace HumanCrossing.Training
{
    /// <summary>Measurements only: no pedestrian control, reward, or vehicle response changes.</summary>
    [Serializable]
    public sealed class TrafficInteractionStats
    {
        public float first_spawn_center_z, first_initial_speed_kmh, first_front_eta_at_spawn_seconds;
        public string first_vehicle_response, first_vehicle_type;
        public float first_front_reached_crosswalk_seconds = -1f;
        public float first_agent_entered_lane_seconds = -1f;
        public float minimum_vehicle_body_distance_m = -1f;
        public float approaching_within_4s_seconds, requested_wait_while_approaching_seconds;
        public float predicted_conflict_seconds;
        public int vehicles_front_reached_crosswalk;
        private float previousTime;
        private bool previousApproach, previousConflict, previousWait, hasSample, initialized;
        private readonly System.Collections.Generic.HashSet<int> reached = new System.Collections.Generic.HashSet<int>();

        public void Record(float time, Vector3 pedestrian, Vector3 desired, ScenarioManager scenario)
        {
            if (scenario == null) return;
            if (!initialized)
            {
                var first = scenario.GetVehicle(1);
                if (first?.Vehicle != null)
                {
                    first_spawn_center_z = first.Sample.spawnDistance;
                    first_initial_speed_kmh = first.Sample.vehicleSpeedMps * 3.6f;
                    first_front_eta_at_spawn_seconds = (first.Sample.spawnDistance - first.Sample.vehicleDimensions.length*.5f) / first.Sample.vehicleSpeedMps;
                    first_vehicle_response = first.Vehicle.ResponseProfile.ToString();
                    first_vehicle_type = first.Sample.vehicleArchetype.ToString();
                    initialized = true;
                }
            }
            Advance(time);
            bool approach = false, conflict = false;
            foreach (var item in scenario.Vehicles)
            {
                var vehicle = item.Vehicle;
                if (vehicle == null) continue;
                Vector3 local = vehicle.transform.InverseTransformPoint(pedestrian);
                float dx = Mathf.Max(0, Mathf.Abs(local.x)-vehicle.Dimensions.width*.5f);
                float dz = Mathf.Max(0, Mathf.Abs(local.z)-vehicle.Dimensions.length*.5f);
                float distance = Mathf.Sqrt(dx*dx+dz*dz);
                if (minimum_vehicle_body_distance_m < 0f || distance < minimum_vehicle_body_distance_m) minimum_vehicle_body_distance_m = distance;
                conflict |= vehicle.ConflictPredicted;
                if (vehicle.Route != null) continue; // ETA here is defined only for the new straight-route suite.
                float front = vehicle.transform.position.z-vehicle.Dimensions.length*.5f;
                if (front <= 0f && reached.Add(item.Index))
                {
                    vehicles_front_reached_crosswalk++;
                    if (item.Index == 1) first_front_reached_crosswalk_seconds = time;
                }
                float gap = front-pedestrian.z;
                if (vehicle.SpeedMps > .05f && gap >= 0f && gap/vehicle.SpeedMps <= 4f) approach = true;
            }
            if (first_agent_entered_lane_seconds < 0f && Mathf.Abs(pedestrian.x-scenario.Config.VehicleLaneCenterX) <= 1.75f)
                first_agent_entered_lane_seconds = time;
            previousApproach = approach; previousConflict = conflict;
            previousWait = new Vector2(desired.x, desired.z).magnitude <= .05f;
            previousTime = time; hasSample = true;
        }
        public void Finish(float time) { Advance(time); previousTime = time; }
        private void Advance(float time)
        {
            if (!hasSample) return;
            float dt = Mathf.Max(0f,time-Mathf.Max(.25f,previousTime));
            if (previousApproach) approaching_within_4s_seconds += dt;
            if (previousApproach && previousWait) requested_wait_while_approaching_seconds += dt;
            if (previousConflict) predicted_conflict_seconds += dt;
        }
    }
}
