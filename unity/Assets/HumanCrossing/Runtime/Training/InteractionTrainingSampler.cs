using System;
using HumanCrossing.Vehicle;

namespace HumanCrossing.Training
{
    public sealed class InteractionTrainingPlan
    {
        public int episode, scenarioSeed;
        public TrafficTestProfile profile;
    }

    /// <summary>Balanced shuffled blocks, jittered operating conditions, seeds outside the fixed test suite.</summary>
    public static class InteractionTrainingSampler
    {
        public const int Version = 1, DefaultSeed = 730000;
        public const string ProfileId = "interaction_train_v1";
        private static readonly string[] Names = {"Near_30","Conflict_45","Fast_60","Gap_Control","Yield_45"};
        private static readonly float[] LoSpeed = {27f,40f,55f,27f,40f}, HiSpeed = {33f,50f,65f,33f,50f};
        private static readonly float[] LoEta = {2.75f,4f,3f,7f,4f}, HiEta = {3.5f,5f,4f,8f,5f};
        private static readonly float[] Intervals = {8f,8f,7.5f,12f,9f};

        public static InteractionTrainingPlan Sample(int seed, int episode)
        {
            if (episode < 1) throw new ArgumentOutOfRangeException(nameof(episode));
            int block=(episode-1)/5, offset=(episode-1)%5;
            var order=new[]{0,1,2,3,4};
            var shuffle=new Random(unchecked(seed ^ (block*486187739)));
            for(int i=4;i>0;i--) { int j=shuffle.Next(i+1);int temp=order[i];order[i]=order[j];order[j]=temp; }
            int family=order[offset];
            var random=new Random(unchecked(seed + episode*104729));
            float speed=Lerp(LoSpeed[family],HiSpeed[family],random.NextDouble());
            float eta=Lerp(LoEta[family],HiEta[family],random.NextDouble());
            float interval=Intervals[family]+Lerp(-.5f,.5f,random.NextDouble());
            // Nominal space for a 0.6m/s walker, including the longest vehicle.
            interval=Math.Max(interval,12f/(speed/3.6f)+(2.5f+.8f)/.6f+.5f);
            var profile=new TrafficTestProfile { name=Names[family], minimumKmh=speed, maximumKmh=speed,
                minimumSpawnMeters=1f, maximumSpawnMeters=100f, initialFrontArrivalSeconds=eta,
                intervalSeconds=interval, capacity=3, overrideVehicleResponse=true,
                vehicleResponse=family==4 ? VehicleResponseProfile.YieldStop : VehicleResponseProfile.NonReactive };
            profile.Validate();
            return new InteractionTrainingPlan {episode=episode,scenarioSeed=random.Next(1000000,500000000),profile=profile};
        }
        private static float Lerp(float lo,float hi,double t) => lo+(hi-lo)*(float)t;
    }
}
