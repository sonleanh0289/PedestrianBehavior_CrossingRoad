using System;
using UnityEngine;

namespace HumanCrossing.Training
{
    public enum Rear2Maneuver { Wait, Retreat, Walk, Walk060, Walk080, Accelerate }
    public enum Rear2ForecastHint { Unassessed, WalkClearObserved, WaitCandidate, RetreatCandidate, AccelerateCandidate, Uncertain }

    public struct Rear2ManeuverEstimate
    {
        public bool Eligible, ObservedCoverage;
        public float Risk, FirstContact, Gap, Seconds;
        public int Slot;
        // 0: linear, -1: possible merge from left, +1: possible merge from right.
        public int MergeSide;
    }

    /// <summary>Read-only mirror of tools/v7_maneuver_forecast.py; no future scene state or policy action.</summary>
    public sealed class Rear2ManeuverForecast
    {
        public const float CurbX = 4f;
        public const int OptionCount = 6;
        private const float Dt = .04f, Radius = .34f, Accel = 2.5f, Brake = 3f;
        private const int Steps = 450;
        private const float LaneX = -2f, JunctionZ = 40f, TurnRadius = 12f, TurnSpeed = 6.9444447f;

        private sealed class Track
        {
            public int Slot, Side;
            public Vector2 Half;
            public readonly Vector2[] Centers = new Vector2[Steps + 1];
            public readonly Vector2[] Headings = new Vector2[Steps + 1];
        }

        private sealed class Branch
        {
            private const int Samples = 128;
            public readonly int Side;
            private readonly Vector2[] points = new Vector2[Samples + 1], headings = new Vector2[Samples + 1];
            private readonly float[] arc = new float[Samples + 1];
            public float Length => arc[Samples];

            public Branch(int side)
            {
                Side = side;
                Vector2 a = new Vector2(LaneX + side * TurnRadius, JunctionZ);
                Vector2 b = new Vector2(LaneX, JunctionZ - TurnRadius);
                var c = new[] { a, a - new Vector2(side * 3.36f, 0f), a - new Vector2(side * 6.72f, 0f),
                    b + new Vector2(0f, 6.72f), b + new Vector2(0f, 3.36f), b };
                for (int i = 0; i <= Samples; i++)
                {
                    float t = i / (float)Samples, u = 1f - t, u2 = u * u, t2 = t * t;
                    points[i] = c[0] * (u2 * u2 * u) + c[1] * (5f * u2 * u2 * t) +
                        c[2] * (10f * u2 * u * t2) + c[3] * (10f * u2 * t2 * t) +
                        c[4] * (5f * u * t2 * t2) + c[5] * (t2 * t2 * t);
                    if (i > 0) arc[i] = arc[i - 1] + Vector2.Distance(points[i - 1], points[i]);
                }
                for (int i = 0; i <= Samples; i++)
                    headings[i] = (points[Mathf.Min(i + 1, Samples)] - points[Mathf.Max(i - 1, 0)]).normalized;
            }

            public bool TryProject(Vector2 center, Vector2 heading, out float distance)
            {
                float along = Side * (center.x - points[0].x);
                distance = -along;
                if (along >= 0f && Mathf.Abs(center.y - JunctionZ) <= 1.2f && -Side * heading.x >= .8f)
                    return true;
                int nearest = 0;
                float gap = float.PositiveInfinity;
                for (int i = 0; i <= Samples; i++)
                {
                    float d = (points[i] - center).sqrMagnitude;
                    if (d < gap) { gap = d; nearest = i; }
                }
                distance = arc[nearest];
                return nearest < Samples && gap <= 1.2f * 1.2f && Vector2.Dot(heading, headings[nearest]) >= .85f;
            }

            public void At(float distance, out Vector2 center, out Vector2 heading)
            {
                if (distance <= 0f)
                {
                    center = points[0] + new Vector2(-Side * distance, 0f);
                    heading = new Vector2(-Side, 0f);
                    return;
                }
                if (distance >= Length)
                {
                    center = points[Samples] - new Vector2(0f, distance - Length);
                    heading = Vector2.down;
                    return;
                }
                int low = 0, high = Samples;
                while (high - low > 1)
                {
                    int mid = (high + low) / 2;
                    if (arc[mid] < distance) low = mid;
                    else high = mid;
                }
                float t = Mathf.InverseLerp(arc[low], arc[high], distance);
                center = Vector2.Lerp(points[low], points[high], t);
                heading = Vector2.Lerp(headings[low], headings[high], t);
            }
        }

        private readonly Branch[] branches = { new Branch(-1), new Branch(1) };
        private readonly Track[] tracks = new Track[40];
        private readonly Vector2[] pedestrian = new Vector2[Steps + 1];
        public int TrackedVehicles { get; private set; }
        public int SkippedVehicles { get; private set; }
        private int trackCount;

        private Track NewTrack(int slot, int side, Vector2 half)
        {
            Track t = tracks[trackCount] ?? (tracks[trackCount] = new Track());
            trackCount++;
            t.Slot = slot; t.Side = side; t.Half = half;
            return t;
        }

        private void ForecastTraffic(float[] obs, Vector2 pos)
        {
            trackCount = SkippedVehicles = TrackedVehicles = 0;
            for (int i = 0; i < 8; i++)
            {
                int k = 5 + 13 * i;
                if (obs[k] <= .5f) continue;
                var heading = new Vector2(obs[k + 7], obs[k + 8]);
                if (Mathf.Abs(obs[k + 1]) >= .999999f || Mathf.Abs(obs[k + 2]) >= .999999f ||
                    Mathf.Abs(obs[k + 4]) >= .999999f || Mathf.Abs(obs[k + 5]) >= .999999f ||
                    obs[k + 9] <= .5f || heading.sqrMagnitude < .25f || obs[k + 11] <= 0f || obs[k + 12] <= 0f)
                {
                    SkippedVehicles++;
                    continue;
                }
                TrackedVehicles++;
                heading.Normalize();
                Vector2 center = pos + new Vector2(obs[k + 1], obs[k + 2]) * 100f;
                Vector2 velocity = new Vector2(obs[k + 4], obs[k + 5]) * 30f;
                Vector2 half = new Vector2(1.25f * obs[k + 11], 6f * obs[k + 12]);
                Track linear = NewTrack(i, 0, half);
                for (int j = 0; j <= Steps; j++)
                {
                    linear.Centers[j] = center + (j * Dt) * velocity;
                    linear.Headings[j] = heading;
                }
                float observedSpeed = velocity.magnitude;
                if (observedSpeed <= .5f) continue;
                foreach (Branch branch in branches)
                {
                    if (!branch.TryProject(center, heading, out float start)) continue;
                    FillMerge(NewTrack(i, branch.Side, half), branch, start, center, observedSpeed, observedSpeed);
                    FillMerge(NewTrack(i, branch.Side, half), branch, start, center, observedSpeed, observedSpeed * 1.15f);
                }
            }
        }

        private static void FillMerge(Track track, Branch branch, float distance, Vector2 center, float speed, float cruise)
        {
            branch.At(distance, out Vector2 predictedInitial, out _);
            Vector2 offset = center - predictedInitial;
            for (int j = 0; j <= Steps; j++)
            {
                branch.At(distance, out track.Centers[j], out track.Headings[j]);
                track.Centers[j] += offset;
                float cap = distance >= branch.Length ? cruise :
                    Mathf.Min(cruise, Mathf.Sqrt(TurnSpeed * TurnSpeed + 6f * Mathf.Max(0f, -distance)));
                speed += Mathf.Clamp(cap - speed, -3f * Dt, 2f * Dt);
                distance += speed * Dt;
            }
        }

        public void Evaluate(float[] observations, Vector2 position, Vector2 velocity, float spawnX,
            Rear2ManeuverEstimate[] options)
        {
            if (options == null || options.Length != OptionCount)
                throw new ArgumentException("Expected six reusable result slots.", nameof(options));
            Array.Clear(options, 0, options.Length);
            if (!PedestrianRiskObservationV7.AreFinite(observations)) return;
            ForecastTraffic(observations, position);
            Vector2 heading = new Vector2(observations[0], observations[1]);
            bool before = position.x < -CurbX;
            bool road = !before && position.x < CurbX + Radius;
            bool towardGoal = observations[2] > 0f && heading.x > .5f;
            float forward = Vector2.Dot(velocity, heading);
            float walk = forward > .2f ? Mathf.Clamp(forward, .45f, 1.15f) : .6f;
            for (int i = 0; i < OptionCount; i++)
            {
                Rear2Maneuver action = (Rear2Maneuver)i;
                bool retreat = action == Rear2Maneuver.Retreat, wait = action == Rear2Maneuver.Wait;
                bool eligible = wait ? before : retreat ?
                    before && position.x >= -5.6f && position.x > spawnX - 1.3f && observations[109] > .7f :
                    towardGoal && (road || (before && action != Rear2Maneuver.Accelerate));
                if (!eligible) continue;
                float speed = wait || retreat ? 0f : action == Rear2Maneuver.Accelerate ? 2.7f :
                    action == Rear2Maneuver.Walk060 ? .6f : action == Rear2Maneuver.Walk080 ? .8f : walk;
                Vector2 p = position, v = velocity;
                float limit = Mathf.Max(spawnX - 1.3f, position.x - .5f), maxX = position.x;
                pedestrian[0] = p;
                int final = Steps;
                for (int j = 1; j <= Steps; j++)
                {
                    Vector2 target = retreat ?
                        new Vector2(-Mathf.Min(.45f, Mathf.Sqrt(2f * Brake * Mathf.Max(0f, p.x - limit))), 0f) :
                        heading * speed;
                    float rate = target.sqrMagnitude <= v.sqrMagnitude || Vector2.Dot(target, v) < 0f ? Brake : Accel;
                    v = Vector2.MoveTowards(v, target, rate * Dt);
                    p += v * Dt;
                    maxX = Mathf.Max(maxX, p.x);
                    pedestrian[j] = p;
                    if (!wait && !retreat && p.x >= CurbX + Radius) { final = j; break; }
                }
                bool complete = wait ? maxX + Radius <= -CurbX + 1e-6f :
                    retreat ? maxX <= -CurbX + 1e-6f && p.x + Radius <= -CurbX + 1e-6f : p.x >= CurbX + Radius;
                options[i] = Score(final, complete && SkippedVehicles == 0 && observations[2] < .999999f);
            }
        }

        private Rear2ManeuverEstimate Score(int last, bool covered)
        {
            var result = new Rear2ManeuverEstimate { Eligible = true, ObservedCoverage = covered, Slot = -1,
                Gap = float.PositiveInfinity, FirstContact = float.PositiveInfinity, Seconds = last * Dt };
            for (int i = 0; i < trackCount; i++)
            {
                Track track = tracks[i];
                Vector2 delta = pedestrian[0] - track.Centers[0];
                float priorStep = 0f;
                for (int j = 0; j <= last; j++)
                {
                    Vector2 next = j < last ? pedestrian[j + 1] - track.Centers[j + 1] : delta;
                    float step = (next - delta).magnitude;
                    Vector2 f = track.Headings[j];
                    float away = Mathf.Max(0f, Mathf.Abs(delta.x * f.y - delta.y * f.x) - track.Half.x);
                    float along = Mathf.Max(0f, Mathf.Abs(Vector2.Dot(delta, f)) - track.Half.y);
                    float gap = Mathf.Sqrt(away * away + along * along) - Radius - .5f * Mathf.Max(step, priorStep);
                    if (gap < result.Gap) { result.Gap = gap; result.Slot = track.Slot; result.MergeSide = track.Side; }
                    if (gap <= 0f) result.FirstContact = Mathf.Min(result.FirstContact, j * Dt);
                    delta = next;
                    priorStep = step;
                }
            }
            result.Risk = Mathf.Clamp01(1f - result.Gap);
            return result;
        }

        public static Rear2ForecastHint Compare(Rear2ManeuverEstimate[] options)
        {
            Rear2ManeuverEstimate walk = options[(int)Rear2Maneuver.Walk];
            if (!walk.Eligible) return Rear2ForecastHint.Unassessed;
            if (Clear(walk)) return Rear2ForecastHint.WalkClearObserved;
            if (walk.Risk >= .5f)
            {
                if (walk.FirstContact <= 3f && Clear(options[(int)Rear2Maneuver.Accelerate]))
                    return Rear2ForecastHint.AccelerateCandidate;
                if (SidewalkClear(options[(int)Rear2Maneuver.Wait])) return Rear2ForecastHint.WaitCandidate;
                if (SidewalkClear(options[(int)Rear2Maneuver.Retreat])) return Rear2ForecastHint.RetreatCandidate;
            }
            return Rear2ForecastHint.Uncertain;
        }

        private static bool Clear(Rear2ManeuverEstimate e) => e.Eligible && e.ObservedCoverage && e.Risk <= .1f;
        private static bool SidewalkClear(Rear2ManeuverEstimate e) =>
            e.Eligible && e.ObservedCoverage && float.IsPositiveInfinity(e.FirstContact) && e.Gap >= .35f;
    }
}
