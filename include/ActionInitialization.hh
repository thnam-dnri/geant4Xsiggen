#pragma once

#include <G4VUserActionInitialization.hh>

class DetectorConstruction;

class ActionInitialization final : public G4VUserActionInitialization {
 public:
  explicit ActionInitialization(const DetectorConstruction* det);
  ~ActionInitialization() override = default;

  void Build() const override;

 private:
  const DetectorConstruction* fDet = nullptr;
};

