using System;
using HumanCrossing.Player;
using HumanCrossing.Trials;
using UnityEngine;

namespace HumanCrossing.Training
{
    /// <summary>Opt-in reset distribution from training recordings only. Does not replay expert actions.</summary>
    [DisallowMultipleComponent, DefaultExecutionOrder(-200)]
    public sealed class DemoSynchronizedReset : MonoBehaviour
    {
        public const string Contract = "raw_decision_crop_reset_v1";
        [Serializable] public sealed class Pose
        {
            public string name, split;
            public Vector3 position, goal, facing;
        }
        [Serializable] public sealed class Catalog
        {
            public string contract, datasetFingerprint;
            public Pose[] poses;
        }
        [SerializeField] private TextAsset catalog;
        [SerializeField] private TrialManager trial;
        [SerializeField] private PlayerController player;
        [SerializeField] private Transform start, goal;
        private Catalog parsed;
        public string DatasetFingerprint => Load().datasetFingerprint;
        public int PoseCount => Load().poses.Length;

        public void Configure(TextAsset data, TrialManager trials, PlayerController controller,
            Transform startTransform, Transform goalTransform)
        {
            catalog=data; trial=trials; player=controller; start=startTransform; goal=goalTransform; parsed=null;
        }
        private Catalog Load()
        {
            if(parsed!=null)return parsed;
            if(catalog==null)throw new InvalidOperationException("Demo sync catalogue missing");
            var candidate=JsonUtility.FromJson<Catalog>(catalog.text);
            if(candidate==null||candidate.contract!=Contract||string.IsNullOrEmpty(candidate.datasetFingerprint)||
                candidate.poses==null||candidate.poses.Length!=32)
                throw new InvalidOperationException("Demo sync requires the versioned 32-training-recording catalogue");
            foreach(var pose in candidate.poses)
            {
                if(pose.split!="train"||string.IsNullOrEmpty(pose.name)||!Finite(pose.position)||!Finite(pose.goal)||
                    !Finite(pose.facing)||Mathf.Abs(pose.facing.y)>.0001f||Mathf.Abs(pose.facing.sqrMagnitude-1f)>.001f)
                    throw new InvalidOperationException("Invalid/held-out demo reset pose; refusing to guess a facing");
            }
            parsed=candidate;return parsed;
        }
        private static bool Finite(Vector3 p) =>
            !float.IsNaN(p.x)&&!float.IsNaN(p.y)&&!float.IsNaN(p.z)&&
            !float.IsInfinity(p.x)&&!float.IsInfinity(p.y)&&!float.IsInfinity(p.z);
        private void Awake()
        {
            Load();
            if(trial==null||player==null||start==null||goal==null)
                throw new InvalidOperationException("Demo sync scene references missing");
        }
        private void OnEnable(){if(trial!=null)trial.TrialPreparing+=ApplyForTrial;}
        private void OnDisable(){if(trial!=null)trial.TrialPreparing-=ApplyForTrial;}
        public void ApplyForTrial(int index)
        {
            var poses=Load().poses;
            var pose=poses[(Math.Max(1,index)-1)%poses.Length];
            start.position=pose.position;
            // Keep the collider's physical height, synchronize only the planar goal.
            goal.position=new Vector3(pose.goal.x,goal.position.y,pose.goal.z);
            // TrialPreparing happens after TrialManager's ordinary reset.
            // ResetTo also increments ResetVersion: V6 clears every history buffer.
            player.ResetTo(pose.position,pose.facing);
        }
    }
}
