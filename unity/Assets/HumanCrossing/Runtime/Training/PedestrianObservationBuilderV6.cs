using HumanCrossing.Player;
using HumanCrossing.Scenarios;
using HumanCrossing.Trials;
using UnityEngine;

namespace HumanCrossing.Training
{
    public static class PedestrianObservationBuilderV6
    {
        public static float[] Build(MotionHistory42 history,PlayerController player,TrialManager trial,
            ScenarioManager scenario,Transform goal)
        {
            if(player==null)return new float[MotionHistory42.Size];
            var car=scenario!=null?scenario.ActiveVehicle:null;
            var snapshot=new MotionSnapshot {
                time=trial!=null?trial.ElapsedSeconds:Time.time,
                position=player.transform.position,velocity=player.CurrentVelocity,
                facing=player.FacingDirection,backward=player.IsMovingBackward,
                goal=goal!=null?goal.position:player.transform.position,
                vehiclePresent=car!=null,vehicleId=scenario!=null?scenario.ActiveVehicleIndex:0
            };
            if(car!=null)
            {
                snapshot.vehiclePosition=car.transform.position;snapshot.vehicleVelocity=car.Velocity;
                snapshot.vehicleType=(int)car.Archetype;
                snapshot.vehicleSize=new Vector3(car.Dimensions.width,car.Dimensions.height,car.Dimensions.length);
            }
            return history.Build(snapshot,player.ResetVersion);
        }
    }
}
