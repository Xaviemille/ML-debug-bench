from sandbox import Sandbox

box = Sandbox()
try:
    print(box.run("python --version"))
    print(box.run("echo hello > /tmp/note.txt"))
    print(box.run("cat /tmp/note.txt"))  
    result = box.run("python -c \"import urllib.request; urllib.request.urlopen('https://example.com')\"")
    print("network blocked: PASS" if "exit code: 1" in result else "network blocked: FAIL")
finally:
    box.close()                        