using System;
using HumanCrossing.Scenarios;
using HumanCrossing.Vehicle;
using UnityEngine;

namespace HumanCrossing.Training
{
    [Serializable]
    public sealed class TrafficTestProfile
    {
        public string name;
        public float minimumKmh, maximumKmh, minimumSpawnMeters, maximumSpawnMeters, intervalSeconds;
        public int capacity = 3;
        [Tooltip("Opt-in straight-route test: first FRONT bumper reaches Z=0 after this many seconds at initial speed; 0 keeps ordinary distance sampling.")]
        public float initialFrontArrivalSeconds;
        public bool overrideVehicleResponse;
        public VehicleResponseProfile vehicleResponse;

        public void Validate()
        {
            if (string.IsNullOrWhiteSpace(name) || minimumKmh <= 0f || maximumKmh < minimumKmh ||
                minimumSpawnMeters < 1f || maximumSpawnMeters < minimumSpawnMeters ||
                intervalSeconds < .25f || capacity < 2 || capacity > 8 ||
                !Finite(minimumKmh) || !Finite(maximumKmh) || !Finite(minimumSpawnMeters) ||
                !Finite(maximumSpawnMeters) || !Finite(intervalSeconds) ||
                !Finite(initialFrontArrivalSeconds) || initialFrontArrivalSeconds < 0f ||
                (initialFrontArrivalSeconds > 0f && !Mathf.Approximately(minimumKmh, maximumKmh)))
                throw new ArgumentException("Invalid multi-traffic test profile: " + name);
        }

        private static bool Finite(float value) => !float.IsNaN(value) && !float.IsInfinity(value);
        public TrafficTestProfile Copy() => (TrafficTestProfile)MemberwiseClone();

        public float ResolveInitialSpawnDistance(ScenarioSample first)
        {
            Validate();
            return initialFrontArrivalSeconds > 0f
                ? first.vehicleSpeedMps * initialFrontArrivalSeconds + first.vehicleDimensions.length * .5f
                : first.spawnDistance;
        }

        public static TrafficTestProfile[] Defaults() => new[]
        {
            Make("Slow", 20f, 40f, 18f, 32f, 5f),
            Make("Urban", 40f, 60f, 22f, 40f, 4.5f),
            Make("Fast", 60f, 80f, 25f, 45f, 4f),
            Make("Stress", 80f, 100f, 25f, 45f, 3.5f)
        };

        private static TrafficTestProfile Make(string label, float lo, float hi, float near, float far, float interval)
            => new TrafficTestProfile { name = label, minimumKmh = lo, maximumKmh = hi,
                minimumSpawnMeters = near, maximumSpawnMeters = far, intervalSeconds = interval, capacity = 3 };
    }

    /// <summary>Decision counters and measured continuous stops; no reward changes.</summary>
    [Serializable]
    public sealed class TrafficTestMotionStats
    {
        public int wait_samples, walk_samples, run_samples, backward_samples;
        public float requested_wait_seconds, longest_requested_wait_seconds;
        public float actual_stopped_seconds, longest_actual_stop_seconds;
        private float lastTime, waitRun, actualRun;
        private bool hasSample, previousWait, previousActualStop;

        public void Record(float elapsed, Vector3 desired, Vector3 actual, bool backward, float walkSpeed)
        {
            Advance(elapsed);
            float speed = new Vector2(desired.x, desired.z).magnitude;
            previousWait = speed <= .05f;
            previousActualStop = new Vector2(actual.x, actual.z).magnitude <= .05f;
            if (previousWait) wait_samples++;
            else if (backward) backward_samples++;
            else if (speed > walkSpeed + .01f) run_samples++;
            else walk_samples++;
            if (!previousWait) waitRun = 0f;
            if (!previousActualStop) actualRun = 0f;
            lastTime = Mathf.Max(lastTime, elapsed);
            hasSample = true;
        }

        public void Finish(float elapsed) { Advance(elapsed); lastTime = Mathf.Max(lastTime, elapsed); }

        private void Advance(float elapsed)
        {
            if (!hasSample) return;
            // Do not count startup stillness as a learned stopping behavior.
            float delta = Mathf.Max(0f, elapsed - Mathf.Max(.25f, lastTime));
            if (previousWait)
            {
                requested_wait_seconds += delta;
                waitRun += delta;
                longest_requested_wait_seconds = Mathf.Max(longest_requested_wait_seconds, waitRun);
            }
            if (previousActualStop)
            {
                actual_stopped_seconds += delta;
                actualRun += delta;
                longest_actual_stop_seconds = Mathf.Max(longest_actual_stop_seconds, actualRun);
            }
        }
    }
}
