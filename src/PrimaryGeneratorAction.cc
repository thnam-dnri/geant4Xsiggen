#include "PrimaryGeneratorAction.hh"

#include <G4Event.hh>
#include <G4GenericMessenger.hh>
#include <G4ParticleGun.hh>
#include <G4ParticleTable.hh>
#include <G4SystemOfUnits.hh>
#include <G4ThreeVector.hh>
#include <Randomize.hh>

#include <cmath>

PrimaryGeneratorAction::PrimaryGeneratorAction() {
  fGun = new G4ParticleGun(1);
  auto* gamma = G4ParticleTable::GetParticleTable()->FindParticle("gamma");
  fGun->SetParticleDefinition(gamma);

  // Defaults; can be overridden via macro commands:
  fGun->SetParticleEnergy(661.7 * keV);
  // Put the source on -z side; bore runs from +z face toward -z into the crystal.
  fGun->SetParticlePosition({0, 0, -100.0 * mm});
  // Momentum direction is randomized per-event (forward hemisphere toward +z).
  fGun->SetParticleMomentumDirection({0, 0, 1});

  fMessenger = new G4GenericMessenger(this, "/siggen/source/", "Source controls");
  fMessenger->DeclareProperty("type", fSource, "Source type: cs137 or co60");
}

PrimaryGeneratorAction::~PrimaryGeneratorAction() {
  delete fMessenger;
  fMessenger = nullptr;
  delete fGun;
  fGun = nullptr;
}

void PrimaryGeneratorAction::GeneratePrimaries(G4Event* event) {
  if (fSource == "co60") {
    // Co-60 emits 1173 and 1332 keV gammas in cascade. For the energy-matched
    // Compton sample, a 50/50 single-gamma approximation is sufficient.
    const double energy_keV = (G4UniformRand() < 0.5) ? 1173.2 : 1332.5;
    fGun->SetParticleEnergy(energy_keV * keV);
  } else {
    fGun->SetParticleEnergy(661.7 * keV);
  }

  // Sample an isotropic direction over a cone around +z:
  // half-angle = 15 degrees, uniform in solid angle within the cone.
  // cos(theta) uniform in [cos(theta_max), 1], phi uniform in [0, 2pi).
  constexpr auto theta_max = 15.0 * CLHEP::deg;
  const auto cos_min = std::cos(theta_max);  // cos(theta_max)
  const auto u = G4UniformRand();
  const auto v = G4UniformRand();
  const auto cos_theta = cos_min + (1.0 - cos_min) * u;
  const auto sin_theta = std::sqrt(std::max(0.0, 1.0 - cos_theta * cos_theta));
  const auto phi = 2.0 * CLHEP::pi * v;
  const auto dx = sin_theta * std::cos(phi);
  const auto dy = sin_theta * std::sin(phi);
  const auto dz = cos_theta;  // forward (+z)
  fGun->SetParticleMomentumDirection(G4ThreeVector(dx, dy, dz));

  fGun->GeneratePrimaryVertex(event);
}
