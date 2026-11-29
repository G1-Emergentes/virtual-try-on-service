@TS02
Feature: 3D model of an accessory for the virtual try-on
  As a Mirage user
  I want to obtain a 3D model of an accessory of my closet
  So that I can see it in 3D and try it on with augmented reality

  Scenario: Generating the 3D model of a supported accessory
    Given an authenticated user who owns a pair of sunglasses in the digital closet
    When the user requests the 3D model of the sunglasses
    Then the model is created with the status "READY"
    And the model can be downloaded as a glTF binary file
    And the model is marked as ready for augmented reality

  Scenario: Requesting a 3D model without authentication
    Given a user who is not authenticated
    When the user requests the 3D model of the sunglasses
    Then the request is rejected with the status 401 and the code "UNAUTHENTICATED"

  Scenario: Requesting a 3D model of a garment that is not an accessory
    Given an authenticated user who owns a top in the digital closet
    When the user requests the 3D model of the top
    Then the request is rejected with the status 422 and the code "UNSUPPORTED_ACCESSORY"

  Scenario: Requesting a 3D model of a garment of another user
    Given an authenticated user
    When the user requests the 3D model of a garment of another user
    Then the request is rejected with the status 404 and the code "GARMENT_NOT_FOUND"

  Scenario: Downloading a model that has not been generated
    Given an authenticated user who owns a pair of sunglasses in the digital closet
    When the user downloads the 3D model of the sunglasses without generating it
    Then the request is rejected with the status 404 and the code "MODEL_NOT_FOUND"

  Scenario: The digital closet is not available
    Given an authenticated user and the digital closet is not available
    When the user requests the 3D model of the sunglasses
    Then the request is rejected with the status 503 and the code "CATALOG_UNAVAILABLE"
