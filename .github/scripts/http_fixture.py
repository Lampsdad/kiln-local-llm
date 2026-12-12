"""A real loopback HTTP server for the client and control tests."""
import socketserver
import threading
from http.server import HTTPServer


class LoopbackServer(HTTPServer):
    def server_bind(self):
        # HTTPServer reverse-resolves 127.0.0.1 here. On hosted macOS that
        # lookup can take 35 seconds. No test needs an external DNS answer.
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = "localhost", self.server_address[1]


def start_server(handler):
    server = LoopbackServer(("127.0.0.1", 0), handler)
    # shutdown() waits for the next poll (half a second by default).
    threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
    return server
