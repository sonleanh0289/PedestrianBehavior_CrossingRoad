using System;
using HumanCrossing.Configuration;
using HumanCrossing.Scenarios;
using HumanCrossing.Trials;
using HumanCrossing.Vehicle;
using UnityEngine;

namespace HumanCrossing.Training
{
    /// <summary>Training-only traffic configuration. Does not own actions, rewards or episode termination.</summary>
    [DisallowMultipleComponent,DefaultExecutionOrder(-250)]
    public sealed class InteractionTrainingEnvironment : MonoBehaviour
    {
        [SerializeField] private ScenarioManager scenario;
        [SerializeField] private TrialManager trial;
        [SerializeField] private int baseSeed=InteractionTrainingSampler.DefaultSeed;
        private ScenarioConfig original, runtime;
        private int episode, resolvedSeed;
        public InteractionTrainingPlan CurrentPlan {get;private set;}
        public float CurrentSpawnDistance {get;private set;}

        public void Configure(ScenarioManager manager,TrialManager trials) {scenario=manager;trial=trials;}
        private void Awake()
        {
            if(scenario==null)scenario=FindAnyObjectByType<ScenarioManager>();
            if(trial==null)trial=FindAnyObjectByType<TrialManager>();
            if(scenario==null||trial==null)throw new InvalidOperationException("Interaction training references missing");
            original=scenario.Config;runtime=Instantiate(original);runtime.name=original.name+" (interaction training runtime)";
            scenario.OverrideScenarioForEvaluation(runtime,original.MaximumVehicleSpeedMps);
            int seed=ReadInt("--interactionTrainSeed",baseSeed);
            int worker=Math.Max(0,ReadInt("--mlagents-port",5005)-5005);
            resolvedSeed=unchecked(seed+worker*1047293);
            Debug.Log("INTERACTION_TRAINING_V1_ACTIVE version=1 baseSeed="+resolvedSeed,this);
        }
        private void OnEnable() { if(trial!=null)trial.TrialPreparing+=Prepare; }
        private void OnDisable() { if(trial!=null)trial.TrialPreparing-=Prepare; }
        private void Prepare(int unusedIndex)
        {
            CurrentPlan=InteractionTrainingSampler.Sample(resolvedSeed,++episode);
            var p=CurrentPlan.profile;
            runtime.Configure("SC_INTERACTION_TRAIN_V1_"+p.name,p.minimumKmh/3.6f,p.maximumKmh/3.6f,
                1f,100f,original.VehicleLaneCenterX,original.TimeoutSeconds,false,CurrentPlan.scenarioSeed);
            var first=ScenarioGenerator.Generate(runtime,CurrentPlan.scenarioSeed);
            CurrentSpawnDistance=p.ResolveInitialSpawnDistance(first);
            runtime.Configure("SC_INTERACTION_TRAIN_V1_"+p.name,first.vehicleSpeedMps,first.vehicleSpeedMps,
                CurrentSpawnDistance,CurrentSpawnDistance,original.VehicleLaneCenterX,original.TimeoutSeconds,false,CurrentPlan.scenarioSeed);
            runtime.ConfigureVehicleResponses(original.NonReactiveWeight,original.SlowDownWeight,original.YieldStopWeight,
                original.EmergencyBrakeWeight,true,p.vehicleResponse);
            scenario.ConfigureBranchEntry(VehicleEntryRoute.Straight);
            scenario.ConfigureContinuousTraffic(true,p.intervalSeconds,p.capacity);
            trial.SetNextEvaluationSeed(CurrentPlan.scenarioSeed);
            Debug.Log("INTERACTION_TRAINING_CASE episode="+episode+" family="+p.name+" eta="+p.initialFrontArrivalSeconds.ToString("F3",System.Globalization.CultureInfo.InvariantCulture)+" seed="+CurrentPlan.scenarioSeed,this);
        }
        private void OnDestroy()
        {
            if(scenario!=null&&original!=null)scenario.RestoreScenarioAfterEvaluation(original);
            if(runtime!=null)Destroy(runtime);
        }
        private static int ReadInt(string name,int fallback)
        {
            string[] args=Environment.GetCommandLineArgs();
            for(int i=0;i<args.Length;i++)
            {
                string value=args[i].StartsWith(name+"=",StringComparison.Ordinal) ? args[i].Substring(name.Length+1)
                    : args[i]==name&&i+1<args.Length ? args[i+1] : null;
                if(value!=null&&int.TryParse(value,out int number))return number;
            }
            return fallback;
        }
    }
}
