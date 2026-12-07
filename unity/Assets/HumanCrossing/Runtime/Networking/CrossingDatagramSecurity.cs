using System;
using System.Security.Cryptography;

namespace HumanCrossing.Networking
{
    /// <summary>HMAC prevents unsolicited pairing/state/reset packets. Trusted LAN only.</summary>
    public static class CrossingDatagramSecurity
    {
        public const int TagSize = 32;
        public static byte[] Sign(byte[] payload, byte[] key)
        {
            if (key == null || key.Length != 32) throw new ArgumentException("Expected 256-bit pairing key.");
            using (var hmac = new HMACSHA256(key))
            {
                byte[] tag = hmac.ComputeHash(payload);
                byte[] datagram = new byte[payload.Length + TagSize];
                Buffer.BlockCopy(payload, 0, datagram, 0, payload.Length);
                Buffer.BlockCopy(tag, 0, datagram, payload.Length, TagSize);
                return datagram;
            }
        }
        public static bool TryVerify(byte[] datagram, byte[] key, out byte[] payload)
        {
            payload = null;
            if (key == null || key.Length != 32 || datagram == null ||
                datagram.Length < 46 + TagSize || datagram.Length > CrossingSyncProtocol.MaxPacketBytes + TagSize) return false;
            int length = datagram.Length - TagSize;
            using (var hmac = new HMACSHA256(key))
            {
                byte[] tag = hmac.ComputeHash(datagram, 0, length);
                int difference = 0;
                for (int i = 0; i < TagSize; i++) difference |= tag[i] ^ datagram[length + i];
                if (difference != 0) return false;
                payload = new byte[length];
                Buffer.BlockCopy(datagram, 0, payload, 0, length);
                return true;
            }
        }
    }
}
