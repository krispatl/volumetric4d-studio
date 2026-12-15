using UnityEditor;
using UnityEngine;
namespace KrispXR.Volumetric4D.Editor
{
    static class CreatePlayer
    {
        [MenuItem("GameObject/Volumetric4D/Player",false,10)]
        static void Create()
        {
            var obj=new GameObject("Volumetric4D Capture");
            Undo.RegisterCreatedObjectUndo(obj,"Create volumetric player");
            obj.AddComponent<VolumetricPlayer>();Selection.activeGameObject=obj;
        }
    }
}
