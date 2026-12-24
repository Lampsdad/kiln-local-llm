# A new, protected DACL removes both inherited and explicit grants to
# other accounts. Use the process identity even on domain-joined PCs.
$ErrorActionPreference = 'Stop'
$file = Get-Item -LiteralPath $env:API_KEY_FILE -Force
if ($file.PSIsContainer -or ($file.Attributes -band [IO.FileAttributes]::ReparsePoint)) { exit 1 }
$sid = [Security.Principal.WindowsIdentity]::GetCurrent().User
$acl = New-Object Security.AccessControl.FileSecurity
$acl.SetAccessRuleProtection($true, $false)
$acl.AddAccessRule([Security.AccessControl.FileSystemAccessRule]::new($sid, 'FullControl', 'Allow'))
[IO.File]::SetAccessControl($file.FullName, $acl)
$actual = [IO.File]::GetAccessControl($file.FullName)
$rules = $actual.GetAccessRules($true, $true, [Security.Principal.SecurityIdentifier])
if (-not $actual.AreAccessRulesProtected -or $rules.Count -ne 1 -or
    $rules[0].IdentityReference -ne $sid -or $rules[0].AccessControlType -ne 'Allow' -or
    $rules[0].FileSystemRights -ne 'FullControl') { exit 1 }
exit 0
