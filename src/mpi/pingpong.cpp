#include <mpi.h>
#include <iostream>
#include <vector>
#include <iomanip>

using namespace std;

void exchange_message(vector<char>& buffer, int n, int rank)
{
    if (rank == 0)
    {
        MPI_Send(buffer.data(), n, MPI_CHAR, 1, 0, MPI_COMM_WORLD);

        MPI_Recv(buffer.data(), n, MPI_CHAR, 1, 0,
                 MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    }
    else
    {
        MPI_Recv(buffer.data(), n, MPI_CHAR, 0, 0,
                 MPI_COMM_WORLD, MPI_STATUS_IGNORE);

        MPI_Send(buffer.data(), n, MPI_CHAR, 0, 0, MPI_COMM_WORLD);
    }
}

int main(int argc, char* argv[])
{
    MPI_Init(&argc, &argv);

    int rank;
    int size;

    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (size != 2)
    {
        if (rank == 0)
        {
            cerr << "This benchmark requires exactly two processes." << endl;
        }

        MPI_Finalize();
        return 1;
    }

    const int maxBytes = 16 * 1024 * 1024;

    vector<char> buffer(maxBytes, 'A');

    if (rank == 0)
    {
        cout << "bytes,trial,iterations,one_way_seconds" << endl;
        cout << setprecision(12);
    }

    for (int n = 1; n <= maxBytes; n *= 2)
    {
        int iterations;

        if (n <= 4096)
            iterations = 1000;
        else if (n <= 1048576)
            iterations = 100;
        else
            iterations = 20;

        for (int trial = 1; trial <= 5; trial++)
        {
            // Warm-up.
            for (int w = 0; w < 10; w++)
            {
                exchange_message(buffer, n, rank);
            }

            MPI_Barrier(MPI_COMM_WORLD);

            double start = MPI_Wtime();

            for (int i = 0; i < iterations; i++)
            {
                exchange_message(buffer, n, rank);
            }

            double elapsed = MPI_Wtime() - start;

            if (rank == 0)
            {
                double oneWay = elapsed / (2.0 * iterations);

                cout << n << ","
                     << trial << ","
                     << iterations << ","
                     << oneWay << endl;
            }
        }
    }

    MPI_Finalize();

    return 0;
}
