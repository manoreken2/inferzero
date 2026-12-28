// A TCP port for tests/test_launcher_run.sh, on 127.0.0.1, chosen by the system so two runs never collide. Linux only.
//   port_holder hold   listens on a free port, prints it, and keeps it until killed (the launcher's busy-port case)
//   port_holder free   prints a port that was free a moment ago, and lets it go (the cases that start the stub server)
// (a few lines of C++ rather than nc, which differs between distributions or is missing: issue #185)
#include <arpa/inet.h>
#include <cstdio>
#include <cstring>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

int main(int argc, char** argv) {
  const bool hold = argc == 2 && std::strcmp(argv[1], "hold") == 0;
  if (!hold && !(argc == 2 && std::strcmp(argv[1], "free") == 0)) {
    std::puts("usage: port_holder hold|free");
    return 2;
  }
  int s = socket(AF_INET, SOCK_STREAM, 0);
  if (s < 0) { std::puts("port_holder: socket failed"); return 1; }
  sockaddr_in a{};
  a.sin_family = AF_INET;
  a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  a.sin_port = 0;  // (the system's choice)
  socklen_t n = sizeof a;
  if (bind(s, reinterpret_cast<sockaddr*>(&a), sizeof a) != 0 || listen(s, 8) != 0 ||
      getsockname(s, reinterpret_cast<sockaddr*>(&a), &n) != 0) {
    std::puts("port_holder: bind or listen failed");
    return 1;
  }
  std::printf("%u\n", static_cast<unsigned>(ntohs(a.sin_port)));
  std::fflush(stdout);
  if (!hold) { close(s); return 0; }
  for (;;) pause();  // (a connection completes in the backlog without accept(): enough for the launcher's check)
}
