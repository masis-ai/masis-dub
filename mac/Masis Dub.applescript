-- Masis Dub droplet: drop videos on the app (or open it and pick one); it asks for the language and runs masis-dub in Terminal.
on run
	set f to choose file with prompt "Pick a video to dub" of type {"public.movie"}
	dubFiles({f})
end run

on open droppedItems
	dubFiles(droppedItems)
end open

on dubFiles(theFiles)
	set masisdub to (POSIX path of (path to home folder)) & ".local/bin/masis-dub"
	set langReply to display dialog "Language to dub into (a code like es, fr, de, hy, ja):" default answer "es" with title "Masis Dub"
	set lang to text returned of langReply
	if lang is "" then return
	set styleReply to display dialog "Wording style (optional), e.g. simple words for small kids:" default answer "" with title "Masis Dub"
	set styleText to text returned of styleReply
	set cmd to ""
	repeat with f in theFiles
		set p to POSIX path of f
		set one to quoted form of masisdub & " " & quoted form of p & " --lang " & quoted form of lang
		if styleText is not "" then set one to one & " --style " & quoted form of styleText
		if cmd is "" then
			set cmd to one
		else
			set cmd to cmd & " && " & one
		end if
	end repeat
	tell application "Terminal"
		activate
		do script "clear; " & cmd & "; echo; echo 'Finished. The dubbed video is next to the original.'"
	end tell
end dubFiles
