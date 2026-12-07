using System;
using UnityEngine;

namespace HumanCrossing.Vehicle
{
    public enum VehicleEntryRoute { Straight, FromLeft, FromRight, Alternating, Mixed }

    /// <summary>Distance-parameterized branch -> smooth turn -> main lane (-Z).</summary>
    public sealed class BranchMergeRoute
    {
        private const int Samples = 128;
        private readonly Vector3[] control = new Vector3[6];
        private readonly float[] arc = new float[Samples + 1];
        private readonly Vector3 approachDirection;
        public VehicleEntryRoute Entry { get; }
        public Vector3 Start { get; }
        public float ApproachLength { get; }
        public float CurveLength => arc[Samples];
        public float MergeDistance => ApproachLength + CurveLength;
        public float TurnSpeed { get; }
        public float DistanceToCrossing => MergeDistance + Mathf.Max(0f, control[5].z);

        public float EstimateArrivalSeconds(float cruise, float deceleration, float acceleration)
        {
            float distance = 0f, speed = cruise, seconds = 0f;
            const float dt = .05f;
            while (distance < DistanceToCrossing && seconds < 120f)
            {
                float limit = SpeedLimit(distance, cruise, deceleration);
                speed = Mathf.MoveTowards(speed, limit, (speed > limit ? deceleration : acceleration) * dt);
                distance += speed * dt; seconds += dt;
            }
            return seconds; // nominal ETA, excluding pedestrian-triggered braking
        }

        public BranchMergeRoute(VehicleEntryRoute entry, float laneX, float junctionZ,
            float radius, float approachLength, float groundY, float turnSpeed)
        {
            if ((entry != VehicleEntryRoute.FromLeft && entry != VehicleEntryRoute.FromRight) ||
                radius < 4f || approachLength < 1f || turnSpeed <= 0f ||
                !Finite(laneX) || !Finite(junctionZ) || !Finite(radius) ||
                !Finite(approachLength) || !Finite(groundY) || !Finite(turnSpeed))
                throw new ArgumentException("Invalid branch route geometry");
            Entry = entry; ApproachLength = approachLength; TurnSpeed = turnSpeed;
            float side = entry == VehicleEntryRoute.FromLeft ? -1f : 1f;
            approachDirection = Vector3.left * side;
            Vector3 a = new Vector3(laneX + side * radius, groundY, junctionZ);
            Vector3 b = new Vector3(laneX, groundY, junctionZ - radius);
            Start = a - approachDirection * approachLength;
            // Collinear control triples give zero curvature at both joins.
            control[0] = a;
            control[1] = a + approachDirection * radius * .28f;
            control[2] = a + approachDirection * radius * .56f;
            control[3] = b + Vector3.forward * radius * .56f;
            control[4] = b + Vector3.forward * radius * .28f;
            control[5] = b;
            Vector3 previous = a;
            for (int i = 1; i <= Samples; i++)
            {
                Vector3 point = Bezier(i / (float)Samples);
                arc[i] = arc[i - 1] + Vector3.Distance(previous, point);
                previous = point;
            }
        }

        public void Evaluate(float distance, out Vector3 position, out Vector3 direction)
        {
            if (distance <= ApproachLength)
            { position = Start + approachDirection * Mathf.Max(0f, distance); direction = approachDirection; return; }
            float curved = distance - ApproachLength;
            if (curved >= CurveLength)
            { position = control[5] + Vector3.back * (curved - CurveLength); direction = Vector3.back; return; }
            int low = 0, high = Samples;
            while (high - low > 1)
            { int mid = (low + high) / 2; if (arc[mid] < curved) low = mid; else high = mid; }
            float t = (low + Mathf.InverseLerp(arc[low], arc[high], curved)) / Samples;
            position = Bezier(t);
            float h = .001f;
            direction = (Bezier(Mathf.Min(1f, t + h)) - Bezier(Mathf.Max(0f, t - h))).normalized;
        }

        public float SpeedLimit(float distance, float cruiseSpeed, float deceleration)
        {
            if (distance >= MergeDistance) return cruiseSpeed;
            float remaining = Mathf.Max(0f, ApproachLength - distance);
            return Mathf.Min(cruiseSpeed, Mathf.Sqrt(TurnSpeed * TurnSpeed +
                2f * Mathf.Max(.1f, deceleration) * remaining));
        }

        public float SteeringAngle(float distance, float wheelbase)
        {
            Evaluate(distance, out _, out Vector3 a);
            Evaluate(distance + .25f, out _, out Vector3 b);
            float curvature = Vector3.SignedAngle(a, b, Vector3.up) * Mathf.Deg2Rad / .25f;
            return Mathf.Clamp(Mathf.Atan(wheelbase * curvature) * Mathf.Rad2Deg, -40f, 40f);
        }

        private Vector3 Bezier(float t)
        {
            float u = 1f - t, u2 = u * u, t2 = t * t;
            return control[0] * (u2 * u2 * u) + control[1] * (5f * u2 * u2 * t) +
                control[2] * (10f * u2 * u * t2) + control[3] * (10f * u2 * t2 * t) +
                control[4] * (5f * u * t2 * t2) + control[5] * (t2 * t2 * t);
        }
        private static bool Finite(float value) => !float.IsNaN(value) && !float.IsInfinity(value);
    }
}
