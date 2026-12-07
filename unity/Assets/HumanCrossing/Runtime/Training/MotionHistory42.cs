using System;
using System.Collections.Generic;
using UnityEngine;

namespace HumanCrossing.Training
{
    [Serializable]
    public struct MotionSnapshot
    {
        public float time;
        public Vector3 position, velocity, facing, goal;
        public bool backward, vehiclePresent;
        public int vehicleId, vehicleType;
        public Vector3 vehiclePosition, vehicleVelocity, vehicleSize;
    }

    /// <summary>Decision-time causal features. Build first, RecordAction afterwards.</summary>
    public sealed class MotionHistory42
    {
        public const int Size=42, Actions=8;
        public const string BehaviorName="PedestrianMotionHistory42V6";
        public const string SchemaId="motion_history42_v6";
        private const float Epsilon=.00001f;
        private readonly List<MotionSnapshot> past=new List<MotionSnapshot>();
        private readonly List<KeyValuePair<float,Vector2>> actions=new List<KeyValuePair<float,Vector2>>();
        private readonly Dictionary<int,Vector2> headings=new Dictionary<int,Vector2>();
        private int resetVersion=int.MinValue;
        private float[] cached;
        private bool stableClock;
        public const string StableClockContract="float32_timestamp_binary64_cutoff_v1";
        public MotionHistory42(bool useStableClock=false) {stableClock=useStableClock;}
        public void SetStableClock(bool enabled)
        {
            if(stableClock==enabled)return;
            stableClock=enabled;Reset();
        }

        public void Reset()
        {
            past.Clear();actions.Clear();headings.Clear();cached=null;resetVersion=int.MinValue;
        }
        public void RecordAction(float time,Vector2 action)
        {
            action=PedestrianAgent.ClampVelocityAction(action);
            if(actions.Count>0 && Mathf.Abs(actions[actions.Count-1].Key-time)<Epsilon)
                actions[actions.Count-1]=new KeyValuePair<float,Vector2>(time,action);
            else actions.Add(new KeyValuePair<float,Vector2>(time,action));
            if(actions.Count>512)actions.RemoveAt(0);
        }
        public float[] Build(MotionSnapshot now,int version)
        {
            if(version!=resetVersion){Reset();resetVersion=version;}
            if(past.Count>0)
            {
                float dt=now.time-past[past.Count-1].time;
                if(Mathf.Abs(dt)<Epsilon)return (float[])cached.Clone();
                if(dt<0f)throw new InvalidOperationException("Motion history clock moved backwards without reset.");
            }
            var x=new float[Size];
            Vector2 pos=Flat(now.position),goalDelta=Flat(now.goal)-pos;
            float distance=goalDelta.magnitude;
            Vector2 goalDirection=distance>1e-6f?goalDelta/distance:Vector2.zero;
            x[0]=goalDirection.x;x[1]=goalDirection.y;x[2]=Unit(distance/20f);
            x[3]=Signed(pos.x/12f);x[4]=Signed((pos.y-now.goal.z)/10f);
            bool previousValid=past.Count>0;
            MotionSnapshot previous=previousValid?past[past.Count-1]:default(MotionSnapshot);
            Vector2 previousVelocity=previousValid?Flat(previous.velocity):Vector2.zero;
            if(previousValid)
            {
                Vector2 face=Flat(previous.facing).normalized;
                x[22]=Signed(previousVelocity.x/4.5f);x[23]=Signed(previousVelocity.y/4.5f);
                x[24]=face.x;x[25]=face.y;x[26]=previous.backward?1f:0f;x[27]=1f;
                x[37]=Signed(Vector2.Dot(previousVelocity,goalDirection)/4.5f);
            }
            for(int i=actions.Count-1;i>=0;i--)
                if(stableClock ? (double)actions[i].Key<(double)now.time-(double)Epsilon
                    : actions[i].Key<now.time-Epsilon)
                {x[28]=actions[i].Value.x;x[29]=actions[i].Value.y;x[30]=1f;break;}
            if(stableClock)
            {
                // Every operand is explicitly promoted before arithmetic. No
                // platform-dependent float intermediate or JIT rounding boundary.
                WriteHistoryStable(x,31,33,(double)now.time-(double).1f+(double)Epsilon);
                WriteHistoryStable(x,34,36,(double)now.time-(double).2f+(double)Epsilon);
            }
            else
            {
                WriteHistory(x,31,33,now.time-.1f);
                WriteHistory(x,34,36,now.time-.2f);
            }
            if(now.vehiclePresent)
            {
                x[5]=1f;
                Vector2 rel=Flat(now.vehiclePosition)-pos,carVelocity=Flat(now.vehicleVelocity);
                Vector2 relativeVelocity=carVelocity-previousVelocity; // Never use current ego velocity.
                x[6]=Signed(rel.x/20f);x[7]=Signed(rel.y/100f);
                x[8]=Signed(carVelocity.x/30f);x[9]=Signed(carVelocity.y/30f);
                if(carVelocity.magnitude>=.05f)headings[now.vehicleId]=carVelocity.normalized;
                if(headings.TryGetValue(now.vehicleId,out Vector2 heading))
                {x[10]=heading.x;x[11]=heading.y;x[12]=1f;}
                x[13]=Unit(now.vehicleSize.x/2.5f);x[14]=Unit(now.vehicleSize.y/3.8f);
                x[15]=Unit(now.vehicleSize.z/12f);x[16+Mathf.Clamp(now.vehicleType,0,3)]=1f;
                x[20]=Signed(relativeVelocity.x/30f);x[21]=Signed(relativeVelocity.y/30f);
                x[38]=Unit(rel.magnitude/100f);
                x[39]=Signed((rel.magnitude>1e-6f?-Vector2.Dot(rel.normalized,relativeVelocity):0f)/30f);
                float t=relativeVelocity.sqrMagnitude>1e-6f
                    ?Mathf.Max(0f,-Vector2.Dot(rel,relativeVelocity)/relativeVelocity.sqrMagnitude):10f;
                x[40]=Unit(t/10f);x[41]=Unit((rel+relativeVelocity*t).magnitude/20f);
            }
            foreach(float v in x)if(float.IsNaN(v)||float.IsInfinity(v))
                throw new InvalidOperationException("Nonfinite motion observation.");
            past.Add(now);if(past.Count>512)past.RemoveAt(0);
            cached=x;return (float[])x.Clone();
        }
        private void WriteHistory(float[] x,int offset,int flag,float target)
        {
            for(int i=past.Count-1;i>=0;i--)
                if(past[i].time<=target+Epsilon)
                {
                    Vector2 v=Flat(past[i].velocity);
                    x[offset]=Signed(v.x/4.5f);x[offset+1]=Signed(v.y/4.5f);x[flag]=1f;return;
                }
        }
        private void WriteHistoryStable(float[] x,int offset,int flag,double cutoff)
        {
            for(int i=past.Count-1;i>=0;i--)
                if((double)past[i].time<=cutoff)
                {
                    Vector2 v=Flat(past[i].velocity);
                    x[offset]=Signed(v.x/4.5f);x[offset+1]=Signed(v.y/4.5f);x[flag]=1f;return;
                }
        }
        public static bool AreFinite(float[] values)
        {
            if(values==null||values.Length!=Size)return false;
            foreach(float v in values)if(float.IsNaN(v)||float.IsInfinity(v))return false;
            return true;
        }
        private static Vector2 Flat(Vector3 v)=>new Vector2(v.x,v.z);
        private static float Signed(float v)=>Mathf.Clamp(v,-1f,1f);
        private static float Unit(float v)=>Mathf.Clamp01(v);
    }
}
