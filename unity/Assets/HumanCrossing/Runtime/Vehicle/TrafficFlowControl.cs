using System.Collections.Generic;
using HumanCrossing.Scenarios;
using UnityEngine;

namespace HumanCrossing.Vehicle
{
    /// <summary>Bounded following distances and one-at-a-time junction reservation.
    /// A kinematic simulation guard, not a real-world autonomous driving model.</summary>
    public static class TrafficFlowControl
    {
        public static bool SpawnIsClear(Vector3 position, Vector3 direction, VehicleDimensions size,
            IReadOnlyList<TrafficVehicle> vehicles, float gap)
        {
            foreach (var item in vehicles)
            {
                var other = item.Vehicle;
                if (other == null) continue;
                if (Overlaps(position, direction, size.width + gap * 2f, size.length + gap * 2f,
                    other.transform.position, other.transform.rotation * Vector3.back,
                    other.Dimensions.width, other.Dimensions.length)) return false;
            }
            return true;
        }

        public static bool Overlaps(Vector3 a, Vector3 forwardA, float widthA, float lengthA,
            Vector3 b, Vector3 forwardB, float widthB, float lengthB)
        {
            Vector3 rightA = Vector3.Cross(Vector3.up, forwardA).normalized;
            Vector3 rightB = Vector3.Cross(Vector3.up, forwardB).normalized;
            Vector3 delta = b - a; delta.y = 0;
            return !Separated(delta, forwardA, forwardA, rightA, lengthA, widthA, forwardB, rightB, lengthB, widthB) &&
                   !Separated(delta, rightA, forwardA, rightA, lengthA, widthA, forwardB, rightB, lengthB, widthB) &&
                   !Separated(delta, forwardB, forwardA, rightA, lengthA, widthA, forwardB, rightB, lengthB, widthB) &&
                   !Separated(delta, rightB, forwardA, rightA, lengthA, widthA, forwardB, rightB, lengthB, widthB);
        }

        private static bool Separated(Vector3 delta, Vector3 axis, Vector3 fa, Vector3 ra, float la, float wa,
            Vector3 fb, Vector3 rb, float lb, float wb)
        {
            float radius = (Mathf.Abs(Vector3.Dot(axis, fa)) * la + Mathf.Abs(Vector3.Dot(axis, ra)) * wa +
                Mathf.Abs(Vector3.Dot(axis, fb)) * lb + Mathf.Abs(Vector3.Dot(axis, rb)) * wb) * .5f;
            return Mathf.Abs(Vector3.Dot(delta, axis)) >= radius;
        }

        private static float GateDistance(VehicleController vehicle, float junctionZ, float gap)
        {
            float buffer = vehicle.Dimensions.length * .5f + gap;
            return vehicle.Route != null
                ? vehicle.Route.ApproachLength - vehicle.RouteDistance - buffer
                : vehicle.transform.position.z - (junctionZ + 6f + buffer);
        }

        private static bool Cleared(VehicleController vehicle, float junctionZ, float radius, float gap) =>
            (vehicle.Route == null || vehicle.RouteDistance >= vehicle.Route.MergeDistance) &&
            vehicle.transform.position.z + vehicle.Dimensions.length * .5f + gap < junctionZ - radius;

        public static void Update(IReadOnlyList<TrafficVehicle> vehicles, ref int junctionOwner,
            bool useJunction, float junctionZ, float radius, float gap, float headway)
        {
            VehicleController owner = null;
            foreach (var item in vehicles)
                if (item.Index == junctionOwner) owner = item.Vehicle;
            if (owner == null || Cleared(owner, junctionZ, radius, gap)) junctionOwner = 0;
            if (useJunction && junctionOwner == 0)
            {
                float earliest = float.PositiveInfinity;
                foreach (var item in vehicles)
                {
                    var v = item.Vehicle;
                    if (v == null || Cleared(v, junctionZ, radius, gap)) continue;
                    float distance = GateDistance(v, junctionZ, gap);
                    float stopping = v.SpeedMps * v.SpeedMps / (2f * v.Dynamics.emergencyDecelerationMps2);
                    if (distance > Mathf.Max(10f, v.SpeedMps * 4f + stopping)) continue;
                    float arrival = distance / Mathf.Max(1f, v.SpeedMps);
                    if (arrival < earliest) { earliest = arrival; junctionOwner = item.Index; }
                }
            }
            foreach (var item in vehicles)
            {
                var v = item.Vehicle;
                if (v == null) continue;
                float speedLimit = float.PositiveInfinity, travelLimit = float.PositiveInfinity;
                float deceleration = v.Dynamics.emergencyDecelerationMps2;
                if (useJunction && item.Index != junctionOwner && !Cleared(v, junctionZ, radius, gap))
                {
                    float remaining = Mathf.Max(0f, GateDistance(v, junctionZ, gap));
                    travelLimit = remaining;
                    speedLimit = Mathf.Sqrt(2f * deceleration * remaining);
                }
                Vector3 forward = v.transform.rotation * Vector3.back;
                Vector3 right = Vector3.Cross(Vector3.up, forward);
                foreach (var other in vehicles)
                {
                    var lead = other.Vehicle;
                    if (lead == null || lead == v) continue;
                    Vector3 leadForward = lead.transform.rotation * Vector3.back;
                    if (Vector3.Dot(forward, leadForward) < .85f) continue;
                    Vector3 delta = lead.transform.position - v.transform.position;
                    float along = Vector3.Dot(delta, forward);
                    if (along <= 0f || Mathf.Abs(Vector3.Dot(delta, right)) >
                        (v.Dimensions.width + lead.Dimensions.width) * .5f + .25f) continue;
                    float free = Mathf.Max(0f, along - (v.Dimensions.length + lead.Dimensions.length) * .5f - gap);
                    travelLimit = Mathf.Min(travelLimit, free);
                    float brakingLimit = Mathf.Sqrt(lead.SpeedMps * lead.SpeedMps + 2f * deceleration * free);
                    speedLimit = Mathf.Min(speedLimit, Mathf.Min(brakingLimit, free / Mathf.Max(.5f, headway)));
                }
                v.SetTrafficConstraint(speedLimit, travelLimit);
            }
        }
    }
}
