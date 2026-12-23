; Compile through build-installer.ps1: inputs are existing validated onedir bundles.
#ifndef AppVersion
  #error Use build-installer.ps1 to supply version and artifact paths.
#endif
#ifndef WindowsVersion
  #error WindowsVersion is required.
#endif
#ifndef DesktopBundle
  #error DesktopBundle is required.
#endif
#ifndef ServerBundle
  #error ServerBundle is required.
#endif
#ifndef OwnershipFile
  #error OwnershipFile is required.
#endif
#ifndef InstallerOutput
  #error InstallerOutput is required.
#endif
#ifndef InstallerBase
  #error InstallerBase is required.
#endif
#define ProductId "DNAO-Analysis.Windows.x64"

[Setup]
AppId={#ProductId}
AppName=ORBA
AppVersion={#AppVersion}
VersionInfoVersion={#WindowsVersion}
DefaultDirName={localappdata}\Programs\DNAO-Analysis
AppendDefaultDirName=no
PrivilegesRequired=lowest
ArchitecturesAllowed=x64os
ArchitecturesInstallIn64BitMode=x64os
MinVersion=10.0
DisableDirPage=no
DisableProgramGroupPage=yes
DefaultGroupName=ORBA
UsePreviousAppDir=yes
UsePreviousSetupType=yes
UsePreviousTasks=yes
DirExistsWarning=no
CloseApplications=no
RestartApplications=no
SetupMutex={#ProductId}.Setup
UninstallDisplayIcon={code:UninstallIcon}
OutputDir={#InstallerOutput}
OutputBaseFilename={#InstallerBase}
Compression=lzma2
SolidCompression=no
DiskSpanning=yes
DiskSliceSize=2000000000
SlicesPerDisk=1
WizardStyle=modern
InfoBeforeFile=installer-readme.txt

[Types]
Name: "full"; Description: "Client + local SAM server + bundled model (recommended)"
Name: "client"; Description: "Client only"
Name: "server"; Description: "SAM server only"
Name: "custom"; Description: "Custom"; Flags: iscustom

[Components]
Name: "desktop"; Description: "Desktop client"; Types: full client; Flags: disablenouninstallwarning
Name: "sam"; Description: "Local SAM server"; Types: full server; Flags: checkablealone disablenouninstallwarning
Name: "sam\model"; Description: "Bundled SAM2.1 large model and defaults (recommended)"; Types: full server; Flags: disablenouninstallwarning

[Tasks]
Name: "startmenu"; Description: "Create Start Menu shortcuts"
Name: "desktopicon"; Description: "Create a Desktop shortcut"; Components: desktop; Flags: unchecked

[Files]
; This first callback detects failed InstallDelete cleanup before any new payload.
Source: "{#SourcePath}\installer-readme.txt"; DestDir: "{app}"; DestName: "README-installation.txt"; Flags: ignoreversion; BeforeInstall: VerifyCleanup
Source: "{#OwnershipFile}"; DestDir: "{app}"; Flags: ignoreversion; AfterInstall: StampDirectory
Source: "{#DesktopBundle}\DNAO-Analysis.exe"; DestDir: "{app}"; Components: desktop; Flags: ignoreversion
Source: "{#DesktopBundle}\_internal\*"; DestDir: "{app}\_internal"; Components: desktop; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "{#DesktopBundle}\licenses\*"; DestDir: "{app}\licenses"; Components: desktop; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "{#ServerBundle}\dnao-sam-server.exe"; DestDir: "{app}\server"; Components: sam; Flags: ignoreversion
Source: "{#ServerBundle}\_internal\*"; DestDir: "{app}\server\_internal"; Components: sam; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "{#ServerBundle}\licenses\*"; DestDir: "{app}\server\licenses"; Components: sam; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "{#ServerBundle}\models\checkpoint.pt"; DestDir: "{app}\server\models"; Components: sam\model; Flags: ignoreversion
Source: "{#ServerBundle}\models\defaults.json"; DestDir: "{app}\server\models"; Components: sam\model; Flags: ignoreversion

[Icons]
Name: "{userprograms}\ORBA\ORBA"; Filename: "{app}\DNAO-Analysis.exe"; WorkingDir: "{app}"; Components: desktop; Tasks: startmenu
Name: "{userprograms}\ORBA\SAM Server (CPU)"; Filename: "{app}\server\dnao-sam-server.exe"; Parameters: "--device cpu"; WorkingDir: "{app}\server"; Components: sam\model; Tasks: startmenu
Name: "{userprograms}\ORBA\SAM Server instructions"; Filename: "{app}\README-installation.txt"; Components: sam; Tasks: startmenu
Name: "{userdesktop}\ORBA"; Filename: "{app}\DNAO-Analysis.exe"; WorkingDir: "{app}"; Components: desktop; Tasks: desktopicon

[InstallDelete]
; Only declared, replaceable program resources. Never sweep {app} or user data.
Type: files; Name: "{app}\DNAO-Analysis.exe"
Type: filesandordirs; Name: "{app}\_internal"
Type: filesandordirs; Name: "{app}\licenses"
Type: files; Name: "{app}\server\dnao-sam-server.exe"
Type: filesandordirs; Name: "{app}\server\_internal"
Type: filesandordirs; Name: "{app}\server\licenses"
Type: filesandordirs; Name: "{app}\server\models"
Type: files; Name: "{userprograms}\ORBA\ORBA.lnk"
Type: files; Name: "{userprograms}\ORBA\SAM Server (CPU).lnk"
Type: files; Name: "{userprograms}\ORBA\SAM Server instructions.lnk"
Type: files; Name: "{userdesktop}\ORBA.lnk"
; Remove legacy shortcuts on upgrade as well.
Type: files; Name: "{userprograms}\DNA Origami Analysis\DNA Origami Analysis.lnk"
Type: files; Name: "{userprograms}\DNA Origami Analysis\SAM Server (CPU).lnk"
Type: files; Name: "{userprograms}\DNA Origami Analysis\SAM Server instructions.lnk"
Type: files; Name: "{userdesktop}\DNA Origami Analysis.lnk"

[UninstallDelete]
Type: dirifempty; Name: "{app}\server"
Type: dirifempty; Name: "{userprograms}\ORBA"
Type: dirifempty; Name: "{userprograms}\DNA Origami Analysis"

[Code]
const
  UninstallKey = 'Software\Microsoft\Windows\CurrentVersion\Uninstall\{#ProductId}_is1';
  RetainedData = 'Uninstall removes program files and shortcuts. Your database, artifacts, SAM launch logs and settings are retained. Application data normally remains in %LOCALAPPDATA%\DNAO-Analysis. Explicit projects and original images are also retained.';

function NormalPath(Path: String): String;
begin
  Result := RemoveBackslashUnlessRoot(ExpandFileName(Path));
end;

function WithinPath(Path, Parent: String): Boolean;
begin
  Path := NormalPath(Path);
  Parent := NormalPath(Parent);
  Result := SameText(Path, Parent) or
    (Pos(UpperCase(AddBackslash(Parent)), UpperCase(AddBackslash(Path))) = 1);
end;

function EmptyDirectory(Directory: String): Boolean;
var
  Entry: TFindRec;
begin
  Result := True;
  if FindFirst(AddBackslash(Directory) + '*', Entry) then begin
    try
      repeat
        if (Entry.Name <> '.') and (Entry.Name <> '..') then begin
          Result := False;
          Break;
        end;
      until not FindNext(Entry);
    finally
      FindClose(Entry);
    end;
  end;
end;

function PlainTree(Path: String): Boolean;
var
  Entry: TFindRec;
begin
  Result := True;
  if FindFirst(Path, Entry) then begin
    try
      Result := (Entry.Attributes and $400) = 0; { FILE_ATTRIBUTE_REPARSE_POINT }
    finally
      FindClose(Entry);
    end;
  end;
  if not Result or not DirExists(Path) then Exit;
  if FindFirst(AddBackslash(Path) + '*', Entry) then begin
    try
      repeat
        if (Entry.Name <> '.') and (Entry.Name <> '..') then begin
          if (Entry.Attributes and $400) <> 0 then Result := False
          else if (Entry.Attributes and FILE_ATTRIBUTE_DIRECTORY) <> 0 then
            Result := PlainTree(AddBackslash(Path) + Entry.Name);
          if not Result then Break;
        end;
      until not FindNext(Entry);
    finally
      FindClose(Entry);
    end;
  end;
end;

function DirectoryProblem(Directory: String): String;
var
  ExistingDirectory, Marker, PreviousVersion, Ancestor, RecordedDirectory, UserProfile, ProfileDrive: String;
  InstalledVersion, NewVersion: Int64;
  Entry: TFindRec;
begin
  Result := '';
  ExistingDirectory := '';
  { There is no Inno userprofile constant. Do not normalize an empty or
    relative environment value: that could silently weaken profile protection. }
  UserProfile := GetEnv('USERPROFILE');
  ProfileDrive := ExtractFileDrive(UserProfile);
  if (UserProfile = '') or (ProfileDrive = '') or
     (Pos(UpperCase(AddBackslash(ProfileDrive)), UpperCase(AddBackslash(UserProfile))) <> 1) or
     not DirExists(UserProfile) then begin
    Result := 'Cannot resolve the Windows user profile. Retry in the Windows account that owns this installation with USERPROFILE set to its existing absolute profile path. No program folders will be cleaned.';
    Exit;
  end;
  Directory := NormalPath(Directory);
  if WithinPath(Directory, ExpandConstant('{localappdata}\DNAO-Analysis')) or
     WithinPath(ExpandConstant('{localappdata}\DNAO-Analysis'), Directory) or
     WithinPath(Directory, ExpandConstant('{win}')) or
     WithinPath(ExpandConstant('{win}'), Directory) or
     WithinPath(UserProfile, Directory) then begin
    Result := 'Choose a separate program directory, outside application data and Windows.';
    Exit;
  end;
  Ancestor := Directory;
  while ExtractFileDir(Ancestor) <> Ancestor do begin
    if FindFirst(Ancestor, Entry) then begin
      try
        if (Entry.Attributes and $400) <> 0 then
          Result := 'Installation directories must not use symbolic links or junctions.';
      finally
        FindClose(Entry);
      end;
    end;
    if Result <> '' then Exit;
    Ancestor := ExtractFileDir(Ancestor);
  end;
  if RegQueryStringValue(HKCU64, UninstallKey, 'InstallLocation', ExistingDirectory) then begin
    if not SameText(Directory, NormalPath(ExistingDirectory)) then begin
      Result := 'An installation already exists at ' + ExistingDirectory + '. Modify it there, or uninstall before choosing another directory.';
      Exit;
    end;
  end;
  Marker := AddBackslash(Directory) + 'dnao-installation.ini';
  { A stamped marker also permits repair after an interrupted first installation,
    before Inno has published its uninstall registry entry. }
  if FileExists(Marker) or (ExistingDirectory <> '') then begin
    RecordedDirectory := GetIniString('Installation', 'Directory', '', Marker);
    if (GetIniString('Installation', 'AppId', '', Marker) <> '{#ProductId}') or
       (RecordedDirectory = '') or not SameText(NormalPath(RecordedDirectory), Directory) then begin
      Result := 'The installation ownership marker is missing or does not match. No program folders will be cleaned.';
      Exit;
    end;
    PreviousVersion := GetIniString('Installation', 'Version', '', Marker);
    if not StrToVersion(PreviousVersion, InstalledVersion) or
       not StrToVersion('{#WindowsVersion}', NewVersion) then begin
      Result := 'Cannot validate the existing installation version.';
      Exit;
    end;
    if ComparePackedVersion(InstalledVersion, NewVersion) > 0 then
      Result := 'A newer version is installed. Uninstall it before installing an older version.';
  end
  else if FileExists(Directory) or not EmptyDirectory(Directory) then
    Result := 'First installation requires an empty directory. Portable bundles are not adopted automatically.';
end;

procedure StampDirectory;
begin
  if not SetIniString('Installation', 'Directory', ExpandConstant('{app}'),
                     ExpandConstant('{app}\dnao-installation.ini')) then
    RaiseException('Cannot record installation ownership. Rerun Setup after correcting directory permissions.');
end;

function ProcessProblem(Directory: String): String;
var
  Locator, Services, Processes, Process: Variant;
  Index, Count: Integer;
  Executable: String;
begin
  Result := '';
  try
    Locator := CreateOleObject('WbemScripting.SWbemLocator');
    Services := Locator.ConnectServer('', 'root\CIMV2');
    Processes := Services.ExecQuery('SELECT ExecutablePath FROM Win32_Process WHERE Name = ''DNAO-Analysis.exe'' OR Name = ''dnao-sam-server.exe''', 'WQL', 0);
    Count := Processes.Count;
    for Index := 0 to Count - 1 do begin
      Process := Processes.ItemIndex(Index);
      if VarIsNull(Process.ExecutablePath) or VarIsEmpty(Process.ExecutablePath) then begin
        Result := 'Cannot inspect a running DNAO process. Close it, or retry in its Windows user account.';
        Exit;
      end;
      Executable := NormalPath(Process.ExecutablePath);
      if SameText(Executable, NormalPath(AddBackslash(Directory) + 'DNAO-Analysis.exe')) or
         SameText(Executable, NormalPath(AddBackslash(Directory) + 'server\dnao-sam-server.exe')) then begin
        Result := 'Close the desktop and SAM server from this installation, then retry. Setup does not terminate processes.';
        Exit;
      end;
    end;
  except
    Result := 'Cannot verify whether installed programs are running. Check Windows Management Instrumentation and retry. No processes will be terminated.';
    Log(GetExceptionMessage);
  end;
end;

function PrepareToInstall(var NeedsRestart: Boolean): String;
var
  Directory: String;
begin
  Directory := ExpandConstant('{app}');
  Result := DirectoryProblem(Directory);
  if Result <> '' then Exit;
  if not WizardIsComponentSelected('desktop') and not WizardIsComponentSelected('sam') then begin
    Result := 'Select the desktop client, SAM server, or both.';
    Exit;
  end;
  if not PlainTree(Directory + '\_internal') or not PlainTree(Directory + '\licenses') or
     not PlainTree(Directory + '\server') then begin
    Result := 'Managed program folders must not contain symbolic links or junctions.';
    Exit;
  end;
  Result := ProcessProblem(Directory);
end;

procedure VerifyCleanup;
begin
  if FileOrDirExists(ExpandConstant('{app}\DNAO-Analysis.exe')) or
     FileOrDirExists(ExpandConstant('{app}\_internal')) or
     FileOrDirExists(ExpandConstant('{app}\licenses')) or
     FileOrDirExists(ExpandConstant('{app}\server\dnao-sam-server.exe')) or
     FileOrDirExists(ExpandConstant('{app}\server\_internal')) or
     FileOrDirExists(ExpandConstant('{app}\server\licenses')) or
     FileOrDirExists(ExpandConstant('{app}\server\models')) then
    RaiseException('Could not remove previous program resources. Close programs using this installation and rerun Setup. User data was not removed.');
end;

function UninstallIcon(Param: String): String;
begin
  if WizardIsComponentSelected('desktop') then Result := ExpandConstant('{app}\DNAO-Analysis.exe')
  else Result := ExpandConstant('{app}\server\dnao-sam-server.exe');
end;

function InitializeUninstall: Boolean;
var
  Problem: String;
begin
  Problem := DirectoryProblem(ExpandConstant('{app}'));
  if (Problem = '') and (not PlainTree(ExpandConstant('{app}\_internal')) or
     not PlainTree(ExpandConstant('{app}\licenses')) or
     not PlainTree(ExpandConstant('{app}\server'))) then
    Problem := 'Managed program folders must not contain symbolic links or junctions. Restore the installed folders before uninstalling.';
  if Problem = '' then Problem := ProcessProblem(ExpandConstant('{app}'));
  Result := Problem = '';
  if not Result then SuppressibleMsgBox(Problem, mbError, MB_OK, IDOK)
  else SuppressibleMsgBox(RetainedData, mbInformation, MB_OK, IDOK);
end;
