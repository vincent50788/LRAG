Output docs/demo.gif
Set Width 1000
Set Height 560
Set FontSize 16
Set Framerate 12
Set TypingSpeed 40ms

Type@0ms `curl -s http://127.0.0.1:8000/ask -H 'content-type: application/json' -d `
Type `'{"question": "What do I do if I forget to clock in?"}'`
Type@0ms ` | jq 'del(.sources[].text)'` Enter
Sleep 1s
Hide
Wait+Screen@60s /"sources"/
Show
Sleep 4s
Ctrl+L
Sleep 1s

Type@0ms `curl -s http://127.0.0.1:8000/ask -H 'content-type: application/json' -d `
Type `'{"question": "Does the company give parking spaces to employees?"}'`
Type@0ms ` | jq 'del(.sources[].text)'` Enter
Sleep 1s
Hide
Wait+Screen@60s /"sources"/
Show
Sleep 3s
Sleep 3s