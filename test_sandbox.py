from sandbox import Sandbox

box = Sandbox()
try:
    print(box.run("python --version"))
    print(box.run("echo hello > /tmp/note.txt"))
    print(box.run("cat /tmp/note.txt"))  
    print(box.run("python -c \"import urllib.request; urllib.request.urlopen('https://example.com')\""))
finally:
    box.close()                        