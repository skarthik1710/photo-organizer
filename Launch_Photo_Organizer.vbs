Set WshShell = CreateObject("WScript.Shell")
Set FSO = CreateObject("Scripting.FileSystemObject")
batPath = FSO.GetParentFolderName(WScript.ScriptFullName) & "\Start_Photo_Organizer.bat"
WshShell.Run """" & batPath & """", 0, False
