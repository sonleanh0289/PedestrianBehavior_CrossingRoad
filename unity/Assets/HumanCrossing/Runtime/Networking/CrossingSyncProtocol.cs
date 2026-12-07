using System;
using System.IO;
using HumanCrossing.Player;
using HumanCrossing.Scenarios;
using HumanCrossing.Trials;
using HumanCrossing.Vehicle;
using UnityEngine;

namespace HumanCrossing.Networking
{
    public enum CrossingPacketKind : byte { Hello = 1, Snapshot = 2, Reset = 3, Traffic = 4 }

    public sealed class CrossingTrafficSnapshot
    {
        public string trialId;
        public int focusIndex;
        public TrafficVehicleState[] vehicles = Array.Empty<TrafficVehicleState>();
    }

    public sealed class CrossingSnapshot
    {
        public TrialContext context;
        public TrialState state;
        public TrialOutcome outcome;
        public float elapsed, reward;
        public long acknowledgedReset;
        public int resetVersion, vehicleIndex;
        public Vector3 position, velocity, desiredVelocity, facing;
        public Quaternion rotation = Quaternion.identity;
        public Vector2 command;
        public bool running, backward, hasVehicle, conflict;
        public PedestrianAction action;
        public Vector3 headPosition;
        public Quaternion headRotation = Quaternion.identity;
        public bool leftHandTracked, rightHandTracked, demoCaptureRequested, demoRecording;
        public Vector3 leftHandPosition, rightHandPosition;
        public Quaternion leftHandRotation = Quaternion.identity, rightHandRotation = Quaternion.identity;
        public int acceptedDemos, rejectedDemos;
        public Vector3 visualScale = Vector3.one;
        public bool humanoidRig;
        public Quaternion visualRotation = Quaternion.identity;
        public Vector3 hipsLocalPosition;
        public Quaternion[] bones = CreateBones();
        private static Quaternion[] CreateBones()
        {
            var result = new Quaternion[PedestrianAvatarRig.SyncedBones.Length];
            for (int i = 0; i < result.Length; i++) result[i] = Quaternion.identity;
            return result;
        }
        public ScenarioSample vehicleSample;
        public Vector3 vehiclePosition;
        public Quaternion vehicleRotation = Quaternion.identity;
        public float vehicleSpeed, vehicleTargetSpeed, vehicleAcceleration;
        public VehicleMotionState vehicleMotion;
    }

    public sealed class CrossingPacket
    {
        public CrossingPacketKind kind;
        public Guid client, session;
        public long sequence;
        public CrossingSnapshot snapshot;
        public CrossingTrafficSnapshot traffic;
    }

    /// <summary>Small, versioned UDP datagrams. Never deserialize arbitrary objects.</summary>
    public static class CrossingSyncProtocol
    {
        public const int HeadsetPort = 47778;
        public const int DesktopPort = 47777;
        public const int MaxPacketBytes = 1200;
        private const uint Magic = 0x48585652;
        private const byte Version = 4;
        public const int MaxTrafficVehicles = 8;

        public static byte[] Encode(CrossingPacket packet)
        {
            using (var stream = new MemoryStream())
            using (var writer = new BinaryWriter(stream))
            {
                writer.Write(Magic); writer.Write(Version); writer.Write((byte)packet.kind);
                writer.Write(packet.client.ToByteArray()); writer.Write(packet.session.ToByteArray());
                writer.Write(packet.sequence);
                if (packet.kind == CrossingPacketKind.Snapshot) WriteSnapshot(writer, packet.snapshot);
                if (packet.kind == CrossingPacketKind.Traffic) WriteTraffic(writer, packet.traffic);
                writer.Flush();
                if (stream.Length > MaxPacketBytes) throw new InvalidDataException("Snapshot exceeds LAN datagram limit.");
                return stream.ToArray();
            }
        }

        public static bool TryDecode(byte[] bytes, out CrossingPacket packet)
        {
            packet = null;
            if (bytes == null || bytes.Length > MaxPacketBytes || bytes.Length < 46) return false;
            try
            {
                using (var stream = new MemoryStream(bytes, false))
                using (var reader = new BinaryReader(stream))
                {
                    if (reader.ReadUInt32() != Magic || reader.ReadByte() != Version) return false;
                    var result = new CrossingPacket
                    {
                        kind = ReadEnum<CrossingPacketKind>(reader),
                        client = new Guid(reader.ReadBytes(16)), session = new Guid(reader.ReadBytes(16)),
                        sequence = reader.ReadInt64()
                    };
                    if (result.client == Guid.Empty || result.sequence < 0) return false;
                    if (result.kind == CrossingPacketKind.Snapshot)
                    {
                        if (result.session == Guid.Empty) return false;
                        result.snapshot = ReadSnapshot(reader);
                    }
                    if (result.kind == CrossingPacketKind.Traffic)
                    {
                        if (result.session == Guid.Empty) return false;
                        result.traffic = ReadTraffic(reader);
                    }
                    if (stream.Position != stream.Length) return false;
                    packet = result;
                    return true;
                }
            }
            catch (InvalidDataException) { return false; }
            catch (IOException) { return false; }
            catch (ArgumentException) { return false; }
            catch (OverflowException) { return false; }
            catch (FormatException) { return false; }
        }

        private static void WriteTraffic(BinaryWriter w, CrossingTrafficSnapshot s)
        {
            if (s == null || s.vehicles == null || s.vehicles.Length > MaxTrafficVehicles)
                throw new InvalidDataException("Traffic snapshot exceeds vehicle capacity.");
            WriteText(w, s.trialId); w.Write(s.focusIndex); w.Write((byte)s.vehicles.Length);
            foreach (var v in s.vehicles)
            {
                w.Write(v.index); WriteSample(w, v.sample); WriteVector(w, v.position); WriteRotation(w, v.rotation);
                w.Write(v.speed); w.Write(v.targetSpeed); w.Write(v.acceleration); w.Write((byte)v.motion); w.Write(v.conflict);
            }
        }

        private static CrossingTrafficSnapshot ReadTraffic(BinaryReader r)
        {
            var s = new CrossingTrafficSnapshot { trialId = ReadText(r), focusIndex = r.ReadInt32() };
            int count = r.ReadByte();
            if (string.IsNullOrEmpty(s.trialId) || count > MaxTrafficVehicles) throw new InvalidDataException("Invalid traffic count/trial.");
            s.vehicles = new TrafficVehicleState[count];
            var ids = new System.Collections.Generic.HashSet<int>();
            for (int i = 0; i < count; i++)
            {
                var v = new TrafficVehicleState { index = r.ReadInt32(), sample = ReadSample(r), position = ReadVector(r),
                    rotation = ReadRotation(r), speed = ReadFloat(r), targetSpeed = ReadFloat(r), acceleration = ReadFloat(r),
                    motion = ReadEnum<VehicleMotionState>(r), conflict = r.ReadBoolean() };
                if (v.index < 1 || !ids.Add(v.index) || v.speed < 0f || v.targetSpeed < 0f || v.sample.vehicleSpeedMps <= 0f ||
                    v.sample.vehicleDimensions.width <= 0f || v.sample.vehicleDimensions.height <= 0f || v.sample.vehicleDimensions.length <= 0f)
                    throw new InvalidDataException("Invalid traffic vehicle.");
                s.vehicles[i] = v;
            }
            if (count == 0 ? s.focusIndex != 0 : !ids.Contains(s.focusIndex)) throw new InvalidDataException("Invalid traffic focus.");
            return s;
        }

        private static void WriteSnapshot(BinaryWriter w, CrossingSnapshot s)
        {
            WriteText(w, s.context.subjectId); WriteText(w, s.context.trialId); WriteText(w, s.context.startedAtUtc);
            WriteSample(w, s.context.scenario);
            w.Write((byte)s.state); w.Write((byte)s.outcome);
            w.Write(s.elapsed); w.Write(s.reward); w.Write(s.acknowledgedReset); w.Write(s.resetVersion);
            WriteVector(w, s.position); WriteRotation(w, s.rotation);
            WriteVector(w, s.velocity); WriteVector(w, s.desiredVelocity); WriteVector(w, s.facing);
            w.Write(s.command.x); w.Write(s.command.y);
            w.Write(s.running); w.Write(s.backward); w.Write((byte)s.action);
            WriteVector(w, s.headPosition); WriteRotation(w, s.headRotation);
            w.Write(s.leftHandTracked); WriteVector(w, s.leftHandPosition); WriteRotation(w, s.leftHandRotation);
            w.Write(s.rightHandTracked); WriteVector(w, s.rightHandPosition); WriteRotation(w, s.rightHandRotation);
            w.Write(s.demoCaptureRequested); w.Write(s.demoRecording); w.Write(s.acceptedDemos); w.Write(s.rejectedDemos);
            WriteVector(w, s.visualScale);
            w.Write(s.humanoidRig); WriteRotation(w, s.visualRotation); WriteVector(w, s.hipsLocalPosition);
            if (s.bones == null || s.bones.Length != PedestrianAvatarRig.SyncedBones.Length)
                throw new InvalidDataException("Expected 21 Humanoid bone rotations.");
            for (int i = 0; i < s.bones.Length; i++) WriteRotation(w, s.bones[i]);
            w.Write(s.hasVehicle); w.Write(s.vehicleIndex); WriteSample(w, s.vehicleSample);
            WriteVector(w, s.vehiclePosition); WriteRotation(w, s.vehicleRotation);
            w.Write(s.vehicleSpeed); w.Write(s.vehicleTargetSpeed); w.Write(s.vehicleAcceleration);
            w.Write((byte)s.vehicleMotion); w.Write(s.conflict);
        }

        private static CrossingSnapshot ReadSnapshot(BinaryReader r)
        {
            string subject = ReadText(r), trial = ReadText(r), started = ReadText(r);
            var s = new CrossingSnapshot { context = new TrialContext(subject, trial, ReadSample(r), started) };
            if (string.IsNullOrEmpty(trial)) throw new InvalidDataException("Missing trial ID.");
            s.state = ReadEnum<TrialState>(r); s.outcome = ReadEnum<TrialOutcome>(r);
            s.elapsed = ReadFloat(r); s.reward = ReadFloat(r); s.acknowledgedReset = r.ReadInt64(); s.resetVersion = r.ReadInt32();
            s.position = ReadVector(r); s.rotation = ReadRotation(r);
            s.velocity = ReadVector(r); s.desiredVelocity = ReadVector(r); s.facing = ReadVector(r);
            s.command = new Vector2(ReadFloat(r), ReadFloat(r));
            if (s.elapsed < 0f || s.resetVersion < 0 || s.acknowledgedReset < 0 || s.command.sqrMagnitude > 1.001f)
                throw new InvalidDataException("Invalid trial/action values.");
            s.running = r.ReadBoolean(); s.backward = r.ReadBoolean(); s.action = ReadEnum<PedestrianAction>(r);
            s.headPosition = ReadVector(r); s.headRotation = ReadRotation(r);
            s.leftHandTracked = r.ReadBoolean(); s.leftHandPosition = ReadVector(r); s.leftHandRotation = ReadRotation(r);
            s.rightHandTracked = r.ReadBoolean(); s.rightHandPosition = ReadVector(r); s.rightHandRotation = ReadRotation(r);
            s.demoCaptureRequested = r.ReadBoolean(); s.demoRecording = r.ReadBoolean();
            s.acceptedDemos = r.ReadInt32(); s.rejectedDemos = r.ReadInt32();
            if (s.acceptedDemos < 0 || s.rejectedDemos < 0) throw new InvalidDataException("Invalid demo counts.");
            s.visualScale = ReadVector(r);
            s.humanoidRig = r.ReadBoolean(); s.visualRotation = ReadRotation(r); s.hipsLocalPosition = ReadVector(r);
            for (int i = 0; i < s.bones.Length; i++) s.bones[i] = ReadRotation(r);
            s.hasVehicle = r.ReadBoolean(); s.vehicleIndex = r.ReadInt32(); s.vehicleSample = ReadSample(r);
            s.vehiclePosition = ReadVector(r); s.vehicleRotation = ReadRotation(r);
            s.vehicleSpeed = ReadFloat(r); s.vehicleTargetSpeed = ReadFloat(r); s.vehicleAcceleration = ReadFloat(r);
            s.vehicleMotion = ReadEnum<VehicleMotionState>(r); s.conflict = r.ReadBoolean();
            if (s.vehicleIndex < 0 || (s.hasVehicle && s.vehicleIndex < 1) ||
                s.vehicleSpeed < 0f || s.vehicleTargetSpeed < 0f ||
                s.visualScale.x <= 0f || s.visualScale.y <= 0f || s.visualScale.z <= 0f)
                throw new InvalidDataException("Invalid vehicle/body values.");
            if (s.hasVehicle && (s.vehicleSample.vehicleSpeedMps <= 0f ||
                s.vehicleSample.vehicleDimensions.width <= 0f || s.vehicleSample.vehicleDimensions.height <= 0f ||
                s.vehicleSample.vehicleDimensions.length <= 0f))
                throw new InvalidDataException("Invalid vehicle sample.");
            return s;
        }

        private static void WriteSample(BinaryWriter w, ScenarioSample s)
        {
            WriteText(w, s.scenarioId); w.Write(s.randomSeed);
            w.Write(s.vehicleSpeedMps); w.Write(s.spawnDistance); w.Write(s.estimatedArrivalSeconds);
            w.Write((byte)s.vehicleArchetype); w.Write((byte)s.vehicleResponseProfile);
            w.Write(s.vehicleDimensions.width); w.Write(s.vehicleDimensions.height); w.Write(s.vehicleDimensions.length);
        }
        private static ScenarioSample ReadSample(BinaryReader r)
        {
            return new ScenarioSample
            {
                scenarioId = ReadText(r), randomSeed = r.ReadInt32(), vehicleSpeedMps = ReadFloat(r),
                spawnDistance = ReadFloat(r), estimatedArrivalSeconds = ReadFloat(r),
                vehicleArchetype = ReadEnum<VehicleArchetype>(r), vehicleResponseProfile = ReadEnum<VehicleResponseProfile>(r),
                vehicleDimensions = new VehicleDimensions(ReadFloat(r), ReadFloat(r), ReadFloat(r))
            };
        }
        private static T ReadEnum<T>(BinaryReader r) where T : struct
        {
            T value = (T)Enum.ToObject(typeof(T), r.ReadByte());
            if (!Enum.IsDefined(typeof(T), value)) throw new InvalidDataException("Unknown enum.");
            return value;
        }
        private static float ReadFloat(BinaryReader r)
        {
            float value = r.ReadSingle();
            if (float.IsNaN(value) || float.IsInfinity(value) || Mathf.Abs(value) > 1000000f)
                throw new InvalidDataException("Nonfinite/out-of-bounds value.");
            return value;
        }
        private static void WriteVector(BinaryWriter w, Vector3 v) { w.Write(v.x); w.Write(v.y); w.Write(v.z); }
        private static Vector3 ReadVector(BinaryReader r) { return new Vector3(ReadFloat(r), ReadFloat(r), ReadFloat(r)); }
        private static void WriteRotation(BinaryWriter w, Quaternion q) { w.Write(q.x); w.Write(q.y); w.Write(q.z); w.Write(q.w); }
        private static Quaternion ReadRotation(BinaryReader r)
        {
            var q = new Quaternion(ReadFloat(r), ReadFloat(r), ReadFloat(r), ReadFloat(r));
            float norm = q.x*q.x + q.y*q.y + q.z*q.z + q.w*q.w;
            if (norm < 0.5f || norm > 1.5f) throw new InvalidDataException("Invalid rotation.");
            return q.normalized;
        }
        private static void WriteText(BinaryWriter w, string value)
        {
            value = value ?? string.Empty;
            if (value.Length > 96) throw new InvalidDataException("Text field too long.");
            w.Write(value);
        }
        private static string ReadText(BinaryReader r)
        {
            string value = r.ReadString();
            if (value.Length > 96) throw new InvalidDataException("Text field too long.");
            return value;
        }
    }

    public sealed class CrossingSequenceGate
    {
        private Guid session;
        private long last = -1;
        private readonly System.Collections.Generic.HashSet<Guid> retired = new System.Collections.Generic.HashSet<Guid>();
        public bool Accept(Guid candidate, long sequence)
        {
            if (candidate == Guid.Empty || sequence < 0 || retired.Contains(candidate)) return false;
            if (session != candidate)
            {
                if (session != Guid.Empty) retired.Add(session);
                session = candidate; last = -1;
            }
            if (sequence <= last) return false;
            last = sequence;
            return true;
        }
    }
}
