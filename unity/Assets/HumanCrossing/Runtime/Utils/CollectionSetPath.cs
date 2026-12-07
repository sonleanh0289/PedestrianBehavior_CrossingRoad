using System;
using System.IO;

namespace HumanCrossing.Utils
{
    public static class CollectionSetPath
    {
        public static string Append(string root, string set)
        {
            if (string.IsNullOrEmpty(set)) return root;
            foreach (char c in set)
                if (!(c >= 'a' && c <= 'z') && !(c >= 'A' && c <= 'Z') &&
                    !(c >= '0' && c <= '9') && c != '_' && c != '-')
                    throw new ArgumentException("Collection set must contain only letters, digits, _ or -");
            return Path.Combine(root, set);
        }
    }
}
