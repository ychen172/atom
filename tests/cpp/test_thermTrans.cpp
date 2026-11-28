#include <gtest/gtest.h>
#include "thermTrans.h"
#include <vector>

TEST(CanteraGasTest, Equilibrium)
{
    CanteraGas gas("gri30.yaml");
    std::vector<double> Y(53, 0.0);
    Y[3] = 0.7995602143954822; // O2
    Y[13] = 1.0 - Y[3]; // CH4
    gas.setTPY(300.0,101325.0,Y);
    gas.equiHP();
    std::vector<double> tp = gas.getTP();
    EXPECT_NEAR(tp[0], 3052.2247354855185, 1e-6); //T[K]
}