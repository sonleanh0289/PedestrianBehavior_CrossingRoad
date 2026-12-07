using System;
using System.Collections.Generic;
using HumanCrossing.Player;
using HumanCrossing.Scenarios;
using UnityEngine;

namespace HumanCrossing.Training
{
    [Serializable]
    public struct ObservedVehicleV7
    {
        public int id;
        public Vector3 position, velocity, heading;
        public bool headingValid;
        public float width, length;
    }

    /// <summary>Stateless current geometry, eight vehicles, true footprint TTC.
    /// No previous action, previous ego velocity/facing, delayed velocity, or history flags.
    /// </summary>
    public static class PedestrianObservationBuilderV7
    {
        public const int EgoSize = 5, VehicleSize = 15, MaxVehicles = 8;
        public const int ObservationSize = EgoSize+MaxVehicles*VehicleSize; // 125
        public const int ActionSize = 8;
        public const float TtcHorizon = 10f;
        public const string BehaviorName = "PedestrianMultiVehicle125V7";
        public const string SchemaId = "multivehicle125_no_history_v7";
        public const int FacingObservationSize = ObservationSize + 2;
        public const string FacingBehaviorName = "PedestrianMultiVehicle127FacingV7";
        public const string FacingSchemaId = "multivehicle127_current_facing_v7";

        public static float[] Build(PlayerController player, ScenarioManager scenario, Transform goal, bool includeFacing = false, bool includeTtc = true)
        {
            if (player == null) return new float[includeFacing ? FacingObservationSize : ObservationSize];
            var cars = new List<ObservedVehicleV7>();
            if (scenario != null)
                foreach (var item in scenario.Vehicles)
                {
                    var car = item.Vehicle;
                    if (car == null || !car.gameObject.activeInHierarchy) continue;
                    cars.Add(new ObservedVehicleV7 {
                        id=item.Index, position=car.transform.position, velocity=car.Velocity,
                        heading=car.transform.rotation*Vector3.back, headingValid=true,
                        width=car.Dimensions.width, length=car.Dimensions.length
                    });
                }
            var controller = player.GetComponent<CharacterController>();
            float radius = controller != null
                ? controller.radius*Mathf.Max(Mathf.Abs(player.transform.lossyScale.x),Mathf.Abs(player.transform.lossyScale.z)) : .34f;
            // Current measured velocity is used ONLY for closing speed/TTC, before applying a new action.
            var observations = BuildFromStates(player.transform.position, player.CurrentVelocity,
                goal != null ? goal.position : player.transform.position, cars, radius, includeTtc);
            return includeFacing ? AppendFacing(observations, player.FacingDirection) : observations;
        }

        public static bool IsMultiVehicleSize(int size) => size == ObservationSize || size == FacingObservationSize ||
            size == PedestrianRiskObservationV7.ObservationSize || size == PedestrianManeuverObservationV7.Size;

        public static float[] AppendFacing(float[] observations, Vector3 facing)
        {
            if (observations.Length != ObservationSize)
                throw new ArgumentException("Expected the base 125 observations.", nameof(observations));
            var output = new float[FacingObservationSize];
            Array.Copy(observations, output, ObservationSize);
            output[ObservationSize] = facing.x;
            output[ObservationSize + 1] = facing.z;
            if (!AreFinite(output, true)) throw new InvalidOperationException("Nonfinite V7 facing observation");
            return output;
        }

        public static float[] BuildFromStates(Vector3 position, Vector3 measuredVelocity,
            Vector3 goal, IReadOnlyList<ObservedVehicleV7> vehicles, float pedestrianRadius=.34f, bool includeTtc=true)
        {
            Vector2 pos=Flat(position), egoVelocity=Flat(measuredVelocity), delta=Flat(goal)-pos;
            var x = new float[ObservationSize];
            float distance=delta.magnitude;Vector2 direction=distance>1e-6f?delta/distance:Vector2.zero;
            x[0]=direction.x;x[1]=direction.y;x[2]=Unit(distance/20f);
            x[3]=Signed(pos.x/12f);x[4]=Signed((pos.y-goal.z)/10f);
            var sorted = new List<ObservedVehicleV7>();
            if (vehicles != null) foreach(var car in vehicles) sorted.Add(car);
            // Slot means distance rank, not vehicle identity. All eight runtime cars fit.
            sorted.Sort((a,b)=> {
                int order=(Flat(a.position)-pos).sqrMagnitude.CompareTo((Flat(b.position)-pos).sqrMagnitude);
                return order!=0?order:a.id.CompareTo(b.id);
            });
            for(int i=0;i<Math.Min(MaxVehicles,sorted.Count);i++)
            {
                var car=sorted[i];int k=EgoSize+i*VehicleSize;
                Vector2 rel=Flat(car.position)-pos, velocity=Flat(car.velocity), relative=velocity-egoVelocity;
                Vector2 heading=Flat(car.heading).normalized;
                bool valid=car.headingValid&&heading.sqrMagnitude>.5f;
                float d=rel.magnitude;
                x[k]=1f;x[k+1]=Signed(rel.x/100f);x[k+2]=Signed(rel.y/100f);x[k+3]=Unit(d/150f);
                x[k+4]=Signed(velocity.x/30f);x[k+5]=Signed(velocity.y/30f);x[k+6]=Unit(velocity.magnitude/30f);
                if(valid){x[k+7]=heading.x;x[k+8]=heading.y;x[k+9]=1f;}
                x[k+10]=Signed((d>1e-6f?-Vector2.Dot(rel/d,relative):0f)/30f);
                x[k+11]=Unit(car.width/2.5f);x[k+12]=Unit(car.length/12f);
                if (!includeTtc) continue;
                float ttc=valid?PlanarFootprintTtc.Calculate(rel,relative,heading,car.width,car.length,pedestrianRadius,TtcHorizon)
                    :float.PositiveInfinity;
                x[k+13]=float.IsPositiveInfinity(ttc)?1f:Unit(ttc/TtcHorizon);
                x[k+14]=float.IsPositiveInfinity(ttc)?0f:1f;
            }
            if(!AreFinite(x))throw new InvalidOperationException("Nonfinite V7 observation");
            return x;
        }
        public static bool AreFinite(float[] values) => AreFinite(values, false);

        public static bool AreFinite(float[] values, bool includeFacing)
        {
            if(values==null||values.Length!=(includeFacing ? FacingObservationSize : ObservationSize))return false;
            foreach(float v in values)if(float.IsNaN(v)||float.IsInfinity(v))return false;
            return true;
        }
        private static Vector2 Flat(Vector3 v)=>new Vector2(v.x,v.z);
        private static float Signed(float v)=>Mathf.Clamp(v,-1f,1f);
        private static float Unit(float v)=>Mathf.Clamp01(v);
    }
}
