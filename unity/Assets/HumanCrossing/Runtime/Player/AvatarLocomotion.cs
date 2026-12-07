using UnityEngine;

namespace HumanCrossing.Player
{
    /// <summary>Visual gait parameters only; never used to generate policy actions or root movement.</summary>
    public static class AvatarLocomotion
    {
        public const float IdleThreshold=.05f;
        public const float WalkClipSpeed=2.2f;
        public const float RunClipSpeed=4.5f;
        public static void Resolve(float planarSpeed,bool backward,out float blendSpeed,out float playbackRate)
        {
            if(float.IsNaN(planarSpeed) || float.IsInfinity(planarSpeed) || planarSpeed<=IdleThreshold)
            { blendSpeed=0f; playbackRate=1f; return; }
            // Avoid almost-idle poses when a slow policy command is actually moving the actor.
            // Use a full walking stride, but play it proportionally slower to match travelled distance.
            blendSpeed=Mathf.Clamp(planarSpeed,WalkClipSpeed,RunClipSpeed);
            playbackRate=Mathf.Min(planarSpeed/blendSpeed,2.5f)*(backward?-1f:1f);
        }
    }
}
