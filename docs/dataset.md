# ISL SignSpeak — Dataset Strategy & Licensing

## Target Vocabulary (61 Classes)

| Category | Classes | Count | Model Type |
| :--- | :--- | ---: | :--- |
| `ALPHABET` | `A`–`Z` | 26 | Static (`StaticMLPNet`, 128-dim) |
| `NUMBER` | `0`–`9` | 10 | Static (`StaticMLPNet`, 128-dim) |
| `WORD` | `Hello`, `Thank you`, `Sorry`, `Please`, `Help`, `Yes`, `No`, `Water`, `Food`, `Good`, `Bad`, `Name`, `Friend`, `Home`, `Stop` | 15 | Dynamic (`TemporalLSTMNet`, `(T, 128)`) |
| `PHRASE` | `How are you?`, `What is your name?`, `My name is...`, `I need help.`, `Thank you very much.`, `Where are you going?`, `I am fine.`, `Please help me.`, `Good morning.`, `See you later.` | 10 | Dynamic (`TemporalLSTMNet`, `(T, 128)`) |

## Dataset Sources & Licensing

| Source | Category | Type | License | Signer Metadata |
| :--- | :--- | :--- | :--- | :--- |
| `RealSign62/RealSign-Indian-Sign-Language-Dataset` | `ALPHABET` (`A`–`Z`) | Isolated static ISL images (`Training`/`Validation`/`Testing`) | `CC0-1.0` | Upstream README reports 4 contributors; per-image `signer_id` marked `unavailable` |
| `kirandevraj/ISL-Fingerspelling` | `ALPHABET` (`A`–`Z`) + partial digits | Continuous broadcast fingerspelling MP4s | `CC BY-NC 4.0` | Genuine `signer_00`, `signer_01`, `signer_02` |
| `silentone0725/Indian_Sign_Language_Data.gov_Rencoded` (ISLRTC `0`–`9`) | `NUMBER` (`0`–`9`) | Official ISLRTC isolated digit videos | Open Gov Data (India) | Per-frame `signer_id` unavailable (recording-grouped) |
| Mendeley `y8vg69brn2` (v1) | `WORD` | Holistic `(1662,)` landmark sequences | Mendeley CC BY 4.0 | Per-sequence `signer_id` unavailable (recording-grouped) |
| Mendeley `w7fgy7jvs8` (v3) | `WORD` & `PHRASE` | Static PNG images | `CC BY 4.0` | Per-image `signer_id` unavailable (recording-grouped) |
| Mendeley `7tsw22y96w` (v1) | `ALPHABET` & `NUMBER` | Static JPEG images (33 signers) | `CC BY 4.0` (Research only) | Manual browser download required (`api.data.mendeley.com` returns `401` on nested folders) |

## Raw Alphabet Layout (`datasets/raw/ALPHABET/`)

```text
datasets/raw/ALPHABET/
├── SOURCE_METADATA.json
├── A/
├── B/
├── ...
└── Z/
```

## Recording Custom Multi-Signer Samples

Use `ml.preprocessing.extract_landmarks record` for any single class and signer (all 26 classes do not need to be recorded in one session):

```powershell
.\.venv\Scripts\python.exe -m ml.preprocessing.extract_landmarks record --category ALPHABET --label A --signer signer_01 --samples 30
```
