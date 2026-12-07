using System;
using System.Collections.Generic;
using UnityEngine;

namespace HumanCrossing.Training
{
    // All vectors use the world X/Z plane. A vehicle forecast uses only its
    // observed center, velocity, facing and footprint at the current decision.
    public readonly struct CrossingRiskVehicle
    {
        public readonly int Id;
        public readonly Vector2 Center, Velocity, Forward;
        public readonly float Width, Length;

        public CrossingRiskVehicle(int id, Vector2 center, Vector2 velocity, Vector2 forward, float width, float length)
        {
            Id = id; Center = center; Velocity = velocity; Forward = forward;
            Width = width; Length = length;
        }

        public Vector2 CenterAt(float seconds) => Center + Velocity * seconds;
    }

    public readonly struct CrossingRiskPlan
    {
        public readonly Vector2 Start, Goal;
        public readonly float WalkingSpeed, WaitSeconds, MaxForecastSeconds, Radius, Buffer;
        public float TimeToGoal => WaitSeconds + Vector2.Distance(Start, Goal) / WalkingSpeed;
        public float ForecastSeconds => Mathf.Min(TimeToGoal, MaxForecastSeconds);

        public CrossingRiskPlan(Vector2 start, Vector2 goal, float walkingSpeed, float waitSeconds,
            float maxForecastSeconds, float radius, float buffer)
        {
            Start = start; Goal = goal; WalkingSpeed = walkingSpeed; WaitSeconds = waitSeconds;
            MaxForecastSeconds = maxForecastSeconds; Radius = radius; Buffer = buffer;
        }

        public Vector2 PositionAt(float seconds)
        {
            Vector2 delta = Goal - Start;
            float length = delta.magnitude;
            if (length <= 1e-6f) return Goal;
            return Start + delta * Mathf.Clamp01((seconds - WaitSeconds) * WalkingSpeed / length);
        }
    }

    public readonly struct CrossingRiskResult
    {
        public readonly float Risk, MinClearanceMeters, ForecastSeconds;
        public readonly bool CoversPlan;
        public readonly int ValidVehicles, SkippedVehicles;
        public readonly int? ClosestVehicleId;

        internal CrossingRiskResult(float risk, float clearance, float forecast, bool coversPlan,
            int valid, int skipped, int? closestVehicleId)
        {
            Risk = risk; MinClearanceMeters = clearance; ForecastSeconds = forecast;
            CoversPlan = coversPlan; ValidVehicles = valid; SkippedVehicles = skipped;
            ClosestVehicleId = closestVehicleId;
        }
    }

    /// <summary>Continuous closest clearance for synchronized planar forecasts:
    /// a translating, fixed-yaw vehicle rectangle versus a pedestrian disc.
    /// Risk is a score, not a collision probability or guarantee.</summary>
    public static class CrossingForecastRisk
    {
        public static CrossingRiskResult Evaluate(CrossingRiskPlan plan, IReadOnlyList<CrossingRiskVehicle> vehicles)
        {
            if (vehicles == null) throw new ArgumentNullException(nameof(vehicles));
            if (!Finite(plan.Start) || !Finite(plan.Goal) || !Finite(plan.WalkingSpeed) || plan.WalkingSpeed <= 0f ||
                !Finite(plan.WaitSeconds) || plan.WaitSeconds < 0f || !Finite(plan.MaxForecastSeconds) ||
                plan.MaxForecastSeconds <= 0f || !Finite(plan.Radius) || plan.Radius < 0f ||
                !Finite(plan.Buffer) || plan.Buffer <= 0f || !Finite(plan.TimeToGoal))
                throw new ArgumentException("Invalid crossing risk plan.", nameof(plan));

            float end = plan.ForecastSeconds;
            float waitEnd = Mathf.Min(plan.WaitSeconds, end);
            Vector2 destination = plan.PositionAt(end);
            float clearance = float.PositiveInfinity;
            int valid = 0, skipped = 0;
            int? closest = null;
            foreach (var car in vehicles)
            {
                if (!IsValid(car) || !Finite(car.CenterAt(end))) { skipped++; continue; }
                valid++;
                Vector2 forward = car.Forward.normalized;
                Vector2 right = new Vector2(forward.y, -forward.x);
                Vector2 half = new Vector2(car.Width, car.Length) * .5f;
                Vector2 a = ToCarFrame(plan.Start - car.Center, right, forward);
                Vector2 b = ToCarFrame(plan.Start - car.CenterAt(waitEnd), right, forward);
                Vector2 c = ToCarFrame(destination - car.CenterAt(end), right, forward);
                // Split at the end of waiting: each segment is relative motion
                // over the SAME time interval, not intersecting spatial paths.
                float sq = Mathf.Min(SegmentToBoxSquared(a, b, half), SegmentToBoxSquared(b, c, half));
                float gap = Mathf.Max(0f, Mathf.Sqrt(sq) - plan.Radius);
                if (gap < clearance) { clearance = gap; closest = car.Id; }
            }
            // With a common buffer, the score of the closest vehicle is max_i risk_i.
            return new CrossingRiskResult(Mathf.Clamp01(1f - clearance / plan.Buffer), clearance, end,
                skipped == 0 && end >= plan.TimeToGoal, valid, skipped, closest);
        }

        public static bool IsValid(CrossingRiskVehicle car) =>
            Finite(car.Center) && Finite(car.Velocity) && Finite(car.Forward) &&
            Finite(car.Forward.sqrMagnitude) && car.Forward.sqrMagnitude > 1e-8f &&
            Finite(car.Width) && car.Width > 0f && Finite(car.Length) && car.Length > 0f;

        private static bool Finite(Vector2 v) => Finite(v.x) && Finite(v.y);
        private static bool Finite(float v) => !float.IsNaN(v) && !float.IsInfinity(v);
        private static Vector2 ToCarFrame(Vector2 v, Vector2 right, Vector2 forward) =>
            new Vector2(Vector2.Dot(v, right), Vector2.Dot(v, forward));

        private static float SegmentToBoxSquared(Vector2 a, Vector2 b, Vector2 half)
        {
            Vector2 v = b - a;
            float first = 0f, last = 1f;
            if (Clip(a.x, v.x, half.x, ref first, ref last) &&
                Clip(a.y, v.y, half.y, ref first, ref last)) return 0f;

            float best = Mathf.Min(PointToBoxSquared(a, half), PointToBoxSquared(b, half));
            float lengthSq = v.sqrMagnitude;
            if (lengthSq <= 1e-12f) return best;
            // For a disjoint segment, the minimum is attained by a segment
            // endpoint or a box corner (parallel edges are covered by these).
            for (int x = -1; x <= 1; x += 2)
                for (int y = -1; y <= 1; y += 2)
                {
                    Vector2 delta = new Vector2(x * half.x, y * half.y) - a;
                    float t = Mathf.Clamp01(Vector2.Dot(delta, v) / lengthSq);
                    best = Mathf.Min(best, (delta - v * t).sqrMagnitude);
                }
            return best;
        }

        private static float PointToBoxSquared(Vector2 p, Vector2 half)
        {
            float x = Mathf.Max(0f, Mathf.Abs(p.x) - half.x);
            float y = Mathf.Max(0f, Mathf.Abs(p.y) - half.y);
            return x * x + y * y;
        }

        private static bool Clip(float p, float v, float half, ref float first, ref float last)
        {
            if (Mathf.Abs(v) <= 1e-8f) return Mathf.Abs(p) <= half;
            float a = (-half - p) / v, b = (half - p) / v;
            first = Mathf.Max(first, Mathf.Min(a, b));
            last = Mathf.Min(last, Mathf.Max(a, b));
            return first <= last;
        }
    }
}
