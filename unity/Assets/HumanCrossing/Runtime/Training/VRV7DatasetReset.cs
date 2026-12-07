using System;
using HumanCrossing.Player;
using HumanCrossing.Trials;
using UnityEngine;

namespace HumanCrossing.Training
{
    [DisallowMultipleComponent,DefaultExecutionOrder(-200)]
    public sealed class VRV7DatasetReset : MonoBehaviour
    {
        [Serializable] public sealed class Pose {public string name,split;public Vector3 position,goal,facing;}
        [Serializable] private sealed class Catalog {public string contract,datasetFingerprint;public Pose[] poses;}
        [SerializeField] private TextAsset catalog;
        [SerializeField] private TrialManager trial;
        [SerializeField] private PlayerController player;
        [SerializeField] private Transform start,goal;
        [SerializeField] private bool useFailureRetry;
        private Catalog parsed;
        private VRV7FailureRetryPlan failureRetry;
        public int PoseCount=>Load().poses.Length;
        public string DatasetFingerprint=>Load().datasetFingerprint;
        public void Configure(TextAsset source,TrialManager t,PlayerController p,Transform s,Transform g)
        {catalog=source;trial=t;player=p;start=s;goal=g;parsed=null;}
        public void EnableFailureRetry() => useFailureRetry = true;
        private Catalog Load()
        {
            if(parsed!=null)return parsed;
            if(catalog==null)throw new InvalidOperationException("V7 train-only catalogue missing");
            var c=JsonUtility.FromJson<Catalog>(catalog.text);
            if(c==null||c.contract!="v7_raw_same_decision_v1"||string.IsNullOrEmpty(c.datasetFingerprint)||c.poses==null||c.poses.Length<1)
                throw new InvalidOperationException("Wrong V7 dataset catalogue");
            foreach(var p in c.poses)
                if(p.split!="train"||string.IsNullOrEmpty(p.name)||!Finite(p.position)||!Finite(p.goal)||!Finite(p.facing)||Mathf.Abs(p.facing.sqrMagnitude-1)>.001f)
                    throw new InvalidOperationException("Invalid/held-out V7 reset pose");
            parsed=c;return parsed;
        }
        private static bool Finite(Vector3 p)=>!float.IsNaN(p.x)&&!float.IsNaN(p.y)&&!float.IsNaN(p.z)&&!float.IsInfinity(p.x)&&!float.IsInfinity(p.y)&&!float.IsInfinity(p.z);
        private void Awake()
        {
            Load();
            if(trial==null||player==null||start==null||goal==null)throw new InvalidOperationException("Missing V7 reset references");
            if (useFailureRetry && !Application.isEditor)
            {
                try { failureRetry = VRV7FailureRetryPlan.FromArgs(PoseCount, DatasetFingerprint); }
                catch (Exception error)
                {
                    Debug.LogException(error, this);
                    Application.Quit(2);
                    throw;
                }
            }
        }
        private void OnEnable(){if(trial!=null)trial.TrialPreparing+=Apply;}
        private void OnDisable(){if(trial!=null)trial.TrialPreparing-=Apply;}
        public void Apply(int index)
        {
            var poses=Load().poses;
            var entry = failureRetry?.Select(index);
            if (entry != null)
                trial.SetTrainingScenario(entry.seed, entry.sourceTrialIndex, entry.poseIndex, entry.outcome);
            var pose=poses[entry?.poseIndex ?? (Math.Max(1,index)-1)%poses.Length];
            start.position=pose.position;goal.position=new Vector3(pose.goal.x,goal.position.y,pose.goal.z);
            player.ResetTo(pose.position,pose.facing);
        }
    }
}
