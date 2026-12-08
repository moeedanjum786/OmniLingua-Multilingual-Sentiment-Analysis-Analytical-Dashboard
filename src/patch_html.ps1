Set-Location "D:\SEM7\Text Mining fp"

$html = Get-Content "public\index.html" -Raw -Encoding UTF8

# Fix EN neutral pct span (add id and amber color)
$html = $html -replace '(<div class="text-base font-extrabold text-slate-800 mt-0\.5" id="stat-en-neu-cnt">0</div>\s*)<div class="text-\[11px\] text-slate-500 font-semibold">0\.0%</div>', '$1<div class="text-[11px] text-amber-500 font-semibold" id="stat-en-neu-pct">0.0%</div>'

# Fix FR neutral pct span (add id and amber color)
$html = $html -replace '(<div class="text-base font-extrabold text-slate-800 mt-0\.5" id="stat-fr-neu-cnt">0</div>\s*)<div class="text-\[11px\] text-slate-500 font-semibold">0\.0%</div>', '$1<div class="text-[11px] text-amber-500 font-semibold" id="stat-fr-neu-pct">0.0%</div>'

# Update the info note to amber styling with neutral explanation
$oldNote = '<div class="text-[11px] text-slate-500 leading-relaxed bg-slate-50 p-3 rounded-xl border border-slate-200 flex items-start space-x-2">
              <span class="app-icon w-4 h-4 text-indigo-500 shrink-0 mt-0.5" data-icon="info"></span>
              <span><strong>Classification Protocol:</strong> Ground truth ratings map 1-2&#9733; as Negative and 4-5&#9733; as Positive. Models predict across these verified polarized classes.</span>
            </div>'

$newNote = '<div class="text-[11px] text-slate-600 leading-relaxed bg-amber-50 p-3 rounded-xl border border-amber-200 flex items-start space-x-2">
              <span class="app-icon w-4 h-4 text-amber-500 shrink-0 mt-0.5" data-icon="info"></span>
              <span><strong class="text-amber-700">About Neutral Sentiment:</strong> The MARC dataset excluded 3-star reviews, so Ground Truth has no Neutral labels. ML models flag borderline records as Neutral when a neutral linguistic cue (e.g. &ldquo;just ok&rdquo;, &ldquo;nothing special&rdquo;, &ldquo;moyen&rdquo;) is detected and the confidence margin is &le;38%, or the probability difference is below 8%. Neutral counts reflect these model-detected ambiguous boundary cases only.</span>
            </div>'

# Use simpler regex approach
$html = $html -replace '(<div class="text-\[11px\] text-slate-500 leading-relaxed bg-slate-50 p-3 rounded-xl border border-slate-200 flex items-start space-x-2">[\s\S]*?Classification Protocol[\s\S]*?polarized classes\.</span>\s*</div>)', $newNote.Replace('$', '$$')

[System.IO.File]::WriteAllText("public\index.html", $html, [System.Text.Encoding]::UTF8)
Write-Host "Done. File size: $((Get-Item 'public\index.html').Length) bytes"
