#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

#include "calc_signal.h"
#include "mjd_siggen.h"
#include "point.h"

int main(int argc, char **argv) {
  MJD_Siggen_Setup setup;
  float *signal = NULL;
  char line[1024];

  if (argc < 2) {
    fprintf(stderr, "Usage: %s <config_file_name>\n", argv[0]);
    return 1;
  }

  setup.verbosity = TERSE;
  {
    int saved_stdout = dup(fileno(stdout));
    FILE *null_out = fopen("/dev/null", "w");
    if (saved_stdout >= 0 && null_out != NULL) {
      fflush(stdout);
      dup2(fileno(null_out), fileno(stdout));
    }

    if (signal_calc_init(argv[1], &setup) != 0) {
      if (saved_stdout >= 0) {
        fflush(stdout);
        dup2(saved_stdout, fileno(stdout));
        close(saved_stdout);
      }
      if (null_out != NULL) {
        fclose(null_out);
      }
      fprintf(stderr, "Failed to initialize siggen with %s\n", argv[1]);
      return 2;
    }

    if (saved_stdout >= 0) {
      fflush(stdout);
      dup2(saved_stdout, fileno(stdout));
      close(saved_stdout);
    }
    if (null_out != NULL) {
      fclose(null_out);
    }
  }

  if (setup.ntsteps_out <= 0) {
    fprintf(stderr, "Invalid number of output time steps: %d\n", setup.ntsteps_out);
    signal_calc_finalize(&setup);
    return 2;
  }

  signal = (float *) malloc(setup.ntsteps_out * sizeof(*signal));
  if (signal == NULL) {
    fprintf(stderr, "malloc failed for signal buffer\n");
    signal_calc_finalize(&setup);
    return 3;
  }

  while (fgets(line, sizeof(line), stdin) != NULL) {
    point cart;
    float energy_keV;
    int seg;

    if (line[0] == '\n' || line[0] == '#') {
      continue;
    }
    if (sscanf(line, "%f %f %f %f", &cart.x, &cart.y, &cart.z, &energy_keV) != 4) {
      continue;
    }

    seg = get_signal(cart, signal, &setup);
    if (seg < 0) {
      continue;
    }

    for (int i = 0; i < setup.ntsteps_out; ++i) {
      float value = signal[i] * energy_keV;
      if (i > 0) {
        putchar(' ');
      }
      printf("%.7g", value);
    }
    putchar('\n');
  }

  free(signal);
  signal_calc_finalize(&setup);
  return 0;
}
