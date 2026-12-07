using UnityEngine;

namespace HumanCrossing.Player
{
    /// <summary>Face/jaw/eye bones are descendants of Head, not necessarily named Head.</summary>
    public static class AvatarHeadMask
    {
        public const float HeadWeightThreshold = 0.01f;
        public static bool IsHeadBone(Transform bone, Transform head, Transform neck)
        {
            return bone != null && (bone == neck || (head != null && (bone == head || bone.IsChildOf(head))));
        }
        public static float HeadWeight(BoneWeight weight, bool[] headBones)
        {
            return Contribution(weight.boneIndex0,weight.weight0,headBones)
                + Contribution(weight.boneIndex1,weight.weight1,headBones)
                + Contribution(weight.boneIndex2,weight.weight2,headBones)
                + Contribution(weight.boneIndex3,weight.weight3,headBones);
        }
        private static float Contribution(int index, float weight, bool[] headBones)
            => index >= 0 && index < headBones.Length && headBones[index] ? weight : 0f;

        // Repairs already-built prefabs without changing assets or rebuilding the user's scene.
        // Both pieces still draw for third-person/LAN; only the separate head renderer is hidden in VR.
        public static SkinnedMeshRenderer SeparateRemainingFace(SkinnedMeshRenderer skin, Transform head, Transform neck,
            out Mesh bodyMesh, out Mesh headMesh)
        {
            bodyMesh = headMesh = null;
            Mesh original = skin != null ? skin.sharedMesh : null;
            if (original == null || !original.isReadable || head == null) return null;
            BoneWeight[] weights = original.boneWeights;
            if (weights.Length != original.vertexCount) return null;
            Transform[] bones = skin.bones;
            bool[] headBones = new bool[bones.Length];
            for (int i = 0; i < bones.Length; i++) headBones[i] = IsHeadBone(bones[i],head,neck);
            bool[] headVertices = new bool[weights.Length];
            for (int i = 0; i < weights.Length; i++) headVertices[i] = HeadWeight(weights[i],headBones) > HeadWeightThreshold;
            var bodyIndices = new int[original.subMeshCount][];
            var faceIndices = new int[original.subMeshCount][];
            int count = 0;
            for (int sub = 0; sub < original.subMeshCount; sub++)
            {
                int[] indices = original.GetTriangles(sub);
                var body = new System.Collections.Generic.List<int>();
                var face = new System.Collections.Generic.List<int>();
                for (int i = 0; i < indices.Length; i += 3)
                {
                    var target = headVertices[indices[i]] || headVertices[indices[i+1]] || headVertices[indices[i+2]] ? face : body;
                    target.Add(indices[i]); target.Add(indices[i+1]); target.Add(indices[i+2]);
                }
                bodyIndices[sub] = body.ToArray(); faceIndices[sub] = face.ToArray(); count += face.Count;
            }
            if (count == 0) return null;
            bodyMesh = Object.Instantiate(original); bodyMesh.name = original.name + " (VR body)";
            headMesh = Object.Instantiate(original); headMesh.name = original.name + " (VR face)";
            for (int sub = 0; sub < original.subMeshCount; sub++)
            {
                bodyMesh.SetTriangles(bodyIndices[sub],sub); headMesh.SetTriangles(faceIndices[sub],sub);
            }
            skin.sharedMesh = bodyMesh;
            var faceObject = new GameObject("First Person Hidden Face"); faceObject.transform.SetParent(skin.transform,false);
            var renderer = faceObject.AddComponent<SkinnedMeshRenderer>();
            renderer.sharedMesh = headMesh; renderer.bones = bones; renderer.rootBone = skin.rootBone;
            renderer.sharedMaterials = skin.sharedMaterials; renderer.localBounds = skin.localBounds;
            renderer.updateWhenOffscreen = skin.updateWhenOffscreen;
            renderer.shadowCastingMode = skin.shadowCastingMode; renderer.receiveShadows = skin.receiveShadows;
            renderer.enabled = skin.enabled;
            return renderer;
        }
    }
}
